"""A visible Chrome task browser owned by one persistent worker thread.

The model can act only on controls from the last observation. Browser scripts
below are fixed application code; model-provided JavaScript/selectors are never
executed. Importing or constructing this class does not start a browser.
"""

from concurrent.futures import Future, TimeoutError as FutureTimeout
from copy import deepcopy
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import queue
import re
import socket
import threading
import time
from urllib.parse import urlsplit, urlunsplit
import uuid

from agents.web.browser_safety import NAVIGATION_URL_LIMIT, BrowserSafetyError, classify_action, validate_public_url
from agents.web.chrome_profile import (ChromeProfileError, chrome_cdp_endpoint,
                            chrome_endpoint_is_listening, launch_chrome_profile,
                            profile_from_settings, verify_context_profile,
                            wait_for_chrome_endpoint)
from agents.web.browser_extension import ExtensionBridge
from core.paths import ROOT as PROJECT_DIR


MAX_CONTROLS = 120
MEDIA_CONTROL_SCRIPT = r"""(root, options) => {
  const media = Array.from(document.querySelectorAll('audio,video'));
  const selected = media.slice(0, options.limit);
  if (options.action === 'get_media_volume' || options.action === 'set_media_volume') {
    const setting = options.action === 'set_media_volume';
    const hasLevel = typeof options.percent === 'number' || typeof options.delta === 'number';
    const states = selected.map(element => ({element, volume:element.volume,
      muted:element.muted, paused:element.paused, error:false, desired:null}));
    for (const state of states) {
      if (!setting) continue;
      try {
        state.desired = Math.max(0, Math.min(100, typeof options.percent === 'number'
          ? options.percent : state.volume*100 + (options.delta || 0)));
        const desiredMuted = typeof options.mute === 'boolean' ? options.mute : state.muted;
        const host = location.hostname.toLowerCase().replace(/\.$/, '');
        const youtube = host === 'youtube.com' || host.endsWith('.youtube.com');
        const player = youtube ? state.element.closest('#movie_player') : null;
        if (hasLevel) {
          if (player && typeof player.setVolume === 'function') {
            try { player.setVolume(state.desired); } catch (_) { /* HTML media fallback below. */ }
          }
          state.element.volume = state.desired/100;
        }
        // YouTube's setVolume can alter mute state. Restore it unless the
        // user explicitly requested a mute change, and never play/pause here.
        if (player && (typeof options.mute === 'boolean' || state.element.muted !== desiredMuted)) {
          const method = desiredMuted ? 'mute' : 'unMute';
          if (typeof player[method] === 'function') {
            try { player[method](); } catch (_) { /* HTML media fallback below. */ }
          }
        }
        if (state.element.muted !== desiredMuted) state.element.muted = desiredMuted;
      } catch (_) { state.error = true; }
    }
    // Never await anything in this script: over the extension transport such a
    // wait never resolved, so the call hung the whole browser worker.
    // Volume and mute writes are synchronous; the readback below verifies them.
    const levels = states.map((state, index) => {
      const volume = state.element.volume, muted = state.element.muted, paused = state.element.paused;
      const valid = Number.isFinite(volume) && volume >= 0 && volume <= 1
        && typeof muted === 'boolean' && typeof paused === 'boolean' && state.element.isConnected !== false;
      const desiredMuted = typeof options.mute === 'boolean' ? options.mute : state.muted;
      const verified = valid && !state.error && (!setting ||
        (Math.abs(volume*100-state.desired) <= .1 && muted === desiredMuted && paused === state.paused));
      return {media_index:index, percent:valid ? Number((volume*100).toFixed(2)) : null,
        muted, paused, requested_percent:state.desired, verified,
        changed:setting && (volume !== state.volume || muted !== state.muted)};
    });
    return {media_count:selected.length, verified:levels.filter(item=>item.verified).length,
      changed:levels.filter(item=>item.changed).length, failed:levels.filter(item=>!item.verified).length,
      truncated:media.length > selected.length, media_levels:levels};
  }
  let changed = 0, failed = 0;
  const desiredPaused = options.action === 'pause_media';
  for (const element of selected) {
    try {
      if (element.paused === desiredPaused) continue;
      if (desiredPaused) HTMLMediaElement.prototype.pause.call(element);
      else {
        // Chrome can still refuse a moment later; the caller reads it again.
        const playing = HTMLMediaElement.prototype.play.call(element);
        if (playing && typeof playing.catch === 'function') playing.catch(() => {});
      }
      changed += 1;
    } catch (_) { failed += 1; }
  }
  const verified = selected.filter(element => element.paused === desiredPaused).length;
  return {media_count: selected.length, verified, changed, failed,
          truncated: media.length > selected.length};
}"""
MEDIA_CONTROL_ACTIONS = frozenset(('pause_media', 'resume_media', 'close_tab', 'get_media_volume', 'set_media_volume'))
MEDIA_CONTROL_TARGETS = frozenset(('current', 'youtube', 'all_media'))


def validate_media_control(action, target='current', *, percent=None, delta=None, mute=None):
    if (not isinstance(action, str) or action not in MEDIA_CONTROL_ACTIONS
            or not isinstance(target, str) or target not in MEDIA_CONTROL_TARGETS
            or (target == 'all_media' and action != 'pause_media')):
        raise BrowserRuntimeError('invalid_control')
    changes = {key: value for key, value in {'percent': percent, 'delta': delta, 'mute': mute}.items()
               if value is not None}
    if action != 'set_media_volume' and changes:
        raise BrowserRuntimeError('invalid_control')
    if action == 'set_media_volume' and (not changes or ('percent' in changes and 'delta' in changes)):
        raise BrowserRuntimeError('invalid_control')
    for key, value in changes.items():
        if key == 'mute':
            valid = type(value) is bool
        else:
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and (
                    0 <= value <= 100 if key == 'percent' else -100 <= value <= 100)
            except (OverflowError, ValueError):
                valid = False
        if not valid:
            raise BrowserRuntimeError('invalid_control')
    return {'action': action, 'target': target, **changes}


def _youtube_url(url):
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or '').lower().rstrip('.')
        return parsed.scheme in ('http', 'https') and (host == 'youtube.com' or host.endswith('.youtube.com'))
    except (TypeError, ValueError):
        return False


MAX_TEXT = 12000
RESOURCE_URL_LIMIT = 65536
MAX_MEDIA_FRAMES = 40
# A page that stopped answering blocks the only browser thread. Every bounded
# operation finishes well within this time after its caller gave up.
STUCK_SECONDS = 12

# General observation never reads field values. A separate fixed script reads
# only public search/filter controls approved from their observed metadata.
_METADATA = r"""(el) => {
  const trim = (s, n=180) => String(s || '').replace(/\s+/g, ' ').trim().slice(0,n);
  const visible = (node) => {
    if (!node || !node.isConnected || node.closest('[hidden],[aria-hidden="true"]')) return false;
    const style=getComputedStyle(node), r=node.getBoundingClientRect();
    return style.display!=='none' && style.visibility!=='hidden' && Number(style.opacity)!==0 && r.width>0 && r.height>0;
  };
  if (!visible(el)) return null;
  const tag=el.tagName.toLowerCase(), type=trim(el.type || el.getAttribute('type')).toLowerCase();
  const form=el.form || el.closest('form');
  const dialog=el.closest('dialog,[role="dialog"]');
  const label=el.getAttribute('aria-label') ||
    (el.getAttribute('aria-labelledby') || '').split(/\s+/).map(id=>document.getElementById(id)?.textContent || '').join(' ') ||
    Array.from(el.labels || []).map(node=>node.textContent || '').join(' ');
  const isInput=tag==='input' || tag==='textarea' || el.isContentEditable;
  // A button-like input's value/alt is its visible caption, not user-entered data.
  const caption=tag==='input' && ['button','submit','reset'].includes(type) ? el.value :
    tag==='input' && type==='image' ? el.getAttribute('alt') : '';
  const inferred=tag==='a' ? 'link' : tag==='button' ? 'button' : tag==='select' ? 'combobox' :
    tag==='textarea' || (tag==='input' && !['button','submit','checkbox','radio'].includes(type)) ? 'textbox' :
    type==='checkbox' ? 'checkbox' : type==='radio' ? 'radio' : ['button','submit'].includes(type) ? 'button' : '';
  return {
    role:trim(el.getAttribute('role') || inferred,48), text:isInput ? trim(caption) : trim(el.innerText),
    label:trim(label), tag, type, href:tag==='a' ? String(el.href || '').slice(0,2048) : '',
    form_method:form ? String(form.method || 'get').toLowerCase() : '',
    form_action:form ? String(form.action || location.href).slice(0,2048) : '',
    form_role:form ? trim(form.getAttribute('role'),48) : '',
    form_label:form ? trim(form.getAttribute('aria-label') || form.getAttribute('name')) : '',
    autocomplete:trim(el.getAttribute('autocomplete'),100), name:trim(el.getAttribute('name'),100),
    placeholder:trim(el.getAttribute('placeholder')), download:el.hasAttribute('download'),
    disabled:Boolean(el.disabled || el.getAttribute('aria-disabled')==='true'),
    in_dialog:Boolean(dialog),
    dialog_label:dialog ? trim(dialog.getAttribute('aria-label') ||
      Array.from(dialog.querySelectorAll('h1,h2,h3,[role="heading"]')).slice(0,2).map(node=>node.textContent).join(' ')) : '',
    expanded:el.hasAttribute('aria-expanded') ? el.getAttribute('aria-expanded')==='true' : null,
    selected:el.hasAttribute('aria-selected') ? el.getAttribute('aria-selected')==='true' : null,
    checked:el.hasAttribute('aria-checked') ? el.getAttribute('aria-checked')==='true' :
      ['checkbox','radio'].includes(type) ? Boolean(el.checked) : null,
    options:tag==='select' ? Array.from(el.options).slice(0,60).map(option=>({
      label:trim(option.textContent),value:String(option.value).slice(0,256),disabled:Boolean(option.disabled)
    })) : []
  };
}"""

_SNAPSHOT_SCRIPT = r"""(args) => {
  const metadata = METADATA_FUNCTION;
  const selector='a[href],button,input:not([type="hidden"]),textarea,select,summary,[role="button"],[role="link"],[role="tab"],[role="option"],[role="combobox"],[role="searchbox"],[role="checkbox"],[role="radio"],[contenteditable="true"]';
  const controls=[];
  const candidates=Array.from(document.querySelectorAll(selector)).slice(0,2000).map(el=>{
    const r=el.getBoundingClientRect();
    return {el,dialog:Boolean(el.closest('dialog,[role="dialog"]')),
      viewport:r.bottom>0 && r.right>0 && r.top<innerHeight && r.left<innerWidth};
  }).sort((a,b)=>Number(b.dialog)-Number(a.dialog) || Number(b.viewport)-Number(a.viewport));
  for (const {el} of candidates) {
    if (controls.length>=args.limit) break;
    const data=metadata(el);
    if (!data) continue;
    const id=args.prefix+'-'+controls.length;
    el.setAttribute('data-ina-ref',id);
    controls.push({id,...data});
  }
  const read=(belowTop)=>{
    const parts=[]; let length=0,visited=0;
    if (document.body) {
      const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
      let node;
      while ((node=walker.nextNode()) && length<args.textLimit && ++visited<(belowTop ? 60000 : 12000)) {
        const el=node.parentElement;
        if (!el || el.closest('script,style,noscript,input,textarea,select,[contenteditable],[hidden],[aria-hidden="true"]')) continue;
        if (belowTop && el.getBoundingClientRect().bottom<0) continue;
        const style=getComputedStyle(el);
        if (style.display==='none' || style.visibility==='hidden' || !el.getClientRects().length) continue;
        const text=String(node.textContent || '').replace(/\s+/g,' ').trim();
        if (text) {parts.push(text);length+=text.length+1;}
      }
    }
    return parts.join('\n');
  };
  let text=read(false);
  // A page longer than the limit: after scrolling, read on from the visible part.
  if (text.length>=args.textLimit && scrollY>innerHeight/2) text=read(true);
  return {text:text.slice(0,args.textLimit),controls};
}""".replace("METADATA_FUNCTION", _METADATA)

_PUBLIC_VALUES_SCRIPT = r"""(items) => {
  const metadata=METADATA_FUNCTION, values={};
  for (const item of items) {
    const el=document.querySelector('[data-ina-ref="'+item.id+'"]');
    if (!el || !['input','select','textarea'].includes(el.tagName.toLowerCase())) continue;
    const current=metadata(el);
    if (!current || JSON.stringify(current)!==JSON.stringify(item.expected)) continue;
    values[item.id]=String(el.value || '').slice(0,512);
  }
  return values;
}""".replace("METADATA_FUNCTION", _METADATA)

_PUBLIC_SEARCH_FIELD = re.compile(
    r'\b(search|query|find|lookup|airport|origin|destination|departure|arrival|depart|return|'
    r'cabin|travelers?|passengers?|adults?|children|infants?|from|to|date|time|sort|filter|guests?)\b|'
    r'검색|찾기|조회|공항|출발|도착|목적지|날짜|시간|정렬|필터|인원|좌석.?등급|여행객|탑승객|성인|유아|어린이', re.I)
_PERSONAL_FIELD = re.compile(
    r'password|passwd|passcode|otp|cvv|cvc|credit.?card|card.?number|cc-|api.?key|secret|'
    r'passport|birth|\bdob\b|social.?security|national.?id|email|e-mail|\btel\b|telephone|phone|'
    r'given.?name|family.?name|first.?name|last.?name|full.?name|honorific|street|postal|address|'
    r'비밀번호|인증번호|인증코드|보안코드|여권|생년|생일|주민등록|전화|휴대폰|이메일|성명|주소|카드번호|계좌', re.I)


def _public_value_allowed(control, url, title):
    if control.get('tag') not in ('input', 'select', 'textarea') or control.get('type') in (
            'password', 'hidden', 'file', 'email', 'tel', 'checkbox', 'radio'):
        return False
    metadata = ' '.join(str(control.get(key) or '') for key in
                        ('label', 'text', 'placeholder', 'autocomplete', 'name', 'type'))
    if _PERSONAL_FIELD.search(metadata):
        return False
    autocomplete = str(control.get('autocomplete') or '').split()
    if any(token in ('name', 'username', 'nickname', 'organization', 'country', 'country-name')
           or token.startswith(('address-', 'bday', 'cc-', 'tel-')) for token in autocomplete):
        return False
    if not (control.get('type') in ('search', 'date', 'time', 'datetime-local')
            or control.get('role') == 'searchbox' or _PUBLIC_SEARCH_FIELD.search(metadata)):
        return False
    observed = {'snapshot_id': 'public-field', 'url': url, 'title': title, 'controls': [control]}
    policy = classify_action({'type': 'fill', 'snapshot_id': 'public-field',
                              'id': control['id'], 'value': ''}, observed)
    return policy.get('decision') == 'allow' and policy.get('reason') == 'search_or_filter_input'


class BrowserRuntimeError(RuntimeError):
    def __init__(self, code, message=None):
        self.code = code
        super().__init__(message or code.replace("_", " "))


@dataclass
class _Request:
    operation: str
    arguments: object
    cancelled: object = None
    approval_token: object = None
    future: Future = field(default_factory=Future)
    stop: threading.Event = field(default_factory=threading.Event)


class BrowserRuntime:
    def __init__(self, settings, *, approval_gate=None):
        self.settings = dict(settings or {})
        self.approval_gate = approval_gate
        self.profile_dir = PROJECT_DIR / "runtime" / "browser-profile"
        self._requests = queue.Queue(maxsize=8)
        self._idle = threading.Condition()
        self._pending_requests = 0
        self._closing = threading.Event()
        self._start_lock = threading.Lock()
        self._thread = None
        self._playwright = self._context = self._page = None
        self._browser = None
        self._extension_bridge = None
        self._attached = False
        self._owned_pages = None
        self._current_request = None
        self._connection_dead = False
        self._page_ids = {}  # every open task page, oldest first
        self._openers = {}
        self._refs = {}
        self._last_snapshot = None
        self._observed_url = None
        self._observed_frames = ()
        self._network_cache = {}
        self._dns_cache = {}
        self._blocked_navigation = False
        self._agent_navigation = False
        self._agent_navigation_until = 0.0
        self._commit_navigation_origins = set()
        self._redirect_guards = {}
        self._navigation_timeout = min(15000, max(1000, int(self.settings.get("browser_navigation_timeout_ms", 10000))))

    def snapshot(self, *, cancelled=None, create=False):
        """Observe existing task tabs; only explicit tasks may create/reopen."""
        return self._submit("snapshot", {"create": create is True}, cancelled)

    def navigate(self, url, *, cancelled=None):
        return self._submit("navigate", url, cancelled)

    def new_tab(self, url=None, *, cancelled=None):
        """Open a fresh owned tab; reuse the relay's blank only on first connect."""
        if url is not None and not isinstance(url, str):
            raise BrowserRuntimeError('invalid_request')
        return self._submit('new_tab', url, cancelled)

    def act(self, action, *, cancelled=None, approval_token=None):
        return self._submit("act", deepcopy(action), cancelled, approval_token)

    def control(self, action, target='current', cancelled=None, *, percent=None, delta=None, mute=None):
        """Bounded media/tab actions on existing runtime-owned pages only."""
        arguments = validate_media_control(action, target, percent=percent, delta=delta, mute=mute)
        return self._submit('control', arguments, cancelled)

    def close_replaced_players(self, cancelled=None):
        """Close older Ina YouTube tabs once the current tab is a YouTube page.

        Each job plays in a new tab, so without this a second song request left
        the first one playing underneath it. Internal only: not a model target.
        """
        return self._submit('control', {'action': 'close_tab', 'target': 'replaced_youtube'}, cancelled)

    def close_blank_tab(self):
        """Close the current tab if it still shows the blank start page."""
        return self._submit('control', {'action': 'close_tab', 'target': 'blank_current'}, None)

    def close(self):
        with self._start_lock:
            self._closing.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=15)
        return thread is None or not thread.is_alive()

    def wait_idle(self, timeout=0):
        """Wait for submitted native work to finish, without touching the browser.

        A cancelled caller may return before Playwright finishes its bounded
        operation. GUI owners must drain that operation before handing off.
        Queued requests count too, including those already marked cancelled.
        """
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError('timeout must be finite and nonnegative')
        deadline = time.monotonic() + timeout
        with self._idle:
            while self._pending_requests:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle.wait(remaining)
            return True

    def _request_finished(self):
        with self._idle:
            self._pending_requests -= 1
            self._idle.notify_all()

    def _submit(self, operation, arguments, cancelled, approval_token=None):
        if self._closing.is_set():
            raise BrowserRuntimeError("closed")
        if cancelled is not None and cancelled():
            raise BrowserRuntimeError("cancelled")
        request = _Request(operation, arguments, cancelled, approval_token)
        with self._start_lock:
            if self._closing.is_set():
                raise BrowserRuntimeError('closed')
            if self._thread is None:
                self._thread = threading.Thread(target=self._worker, name="ina-browser", daemon=True)
                self._thread.start()
            with self._idle:
                self._pending_requests += 1
                try:
                    self._requests.put_nowait(request)
                except queue.Full:
                    self._pending_requests -= 1
                    self._idle.notify_all()
                    raise BrowserRuntimeError("busy", "Browser request queue is full.") from None
        deadline = time.monotonic()+(10 if operation == 'control' else 45)
        while True:
            if self._closing.is_set() or (cancelled is not None and cancelled()):
                self._abandon(request)
                raise BrowserRuntimeError("cancelled")
            if time.monotonic() >= deadline:
                self._abandon(request)
                raise BrowserRuntimeError("timeout", "Browser operation timed out.")
            try:
                return request.future.result(timeout=.05)
            except FutureTimeout:
                continue

    def _abandon(self, request):
        request.stop.set()
        timer = threading.Timer(STUCK_SECONDS, self._break_stuck, (request,))
        timer.daemon = True
        timer.start()

    def _break_stuck(self, request):
        """Free a worker that a frozen page still holds, by dropping the connection.

        Reading a page whose script never ends has no time limit of its own. The
        tabs stay open in Chrome; the next browser task connects again.
        """
        bridge = self._extension_bridge
        if self._current_request is request and bridge is not None:
            logging.getLogger('ina').warning('Browser page stopped responding; reconnecting on the next task.')
            bridge.kill()

    def _check(self, request):
        if self._closing.is_set() or request.stop.is_set() or (request.cancelled is not None and request.cancelled()):
            raise BrowserRuntimeError("cancelled")

    def _worker(self):
        try:
            while not self._closing.is_set():
                try:
                    request = self._requests.get(timeout=.05)
                except queue.Empty:
                    self._pump_events()
                    continue
                request.future.set_running_or_notify_cancel()
                try:
                    self._current_request = request
                    self._check(request)
                    self._agent_navigation = True
                    if request.operation == 'control':
                        result = self._control(request)
                        self._check(request)
                        request.future.set_result(result)
                        continue
                    if request.operation == 'new_tab':
                        result = self._new_tab(request)
                        try:
                            self._check(request)
                        except BrowserRuntimeError:
                            created = self._page
                            if created is not None and self._page_ids.get(created) == result.get('page_id'):
                                self._event(created.close)
                                self._page_closed(created)
                            raise
                        request.future.set_result(result)
                        continue
                    if request.operation == "navigate":
                        destination = self._navigation_destination(request.arguments)
                    create = request.operation == 'navigate' or (
                        request.operation == 'snapshot' and request.arguments.get('create') is True)
                    available = self._ensure_browser(create=create)
                    self._check(request)
                    if not available:
                        if request.operation == 'act':
                            raise BrowserRuntimeError('stale', 'The task tab was closed; start a new browser task.')
                        request.future.set_result(self._empty_snapshot())
                        continue
                    if request.operation == "navigate":
                        self._invalidate()
                        self._blocked_navigation = False
                        result = self._navigate(request, destination)
                    elif request.operation == "snapshot":
                        result = self._snapshot(request)
                    else:
                        result = self._act(request)
                    self._check(request)
                    request.future.set_result(result)
                except BrowserRuntimeError as error:
                    request.future.set_exception(error)
                except BrowserSafetyError as error:
                    request.future.set_exception(BrowserRuntimeError("denied", str(getattr(error, "code", "unsafe_destination"))))
                except Exception as error:
                    code = "timeout" if "timeout" in type(error).__name__.lower() else "browser_error"
                    # Never return driver traces, profile paths, cookies or page values.
                    request.future.set_exception(BrowserRuntimeError(code, "Browser operation failed."))
                finally:
                    self._current_request = None
                    self._agent_navigation = False
                    if request.operation == 'act':
                        # A click handler may navigate after an await or timer.
                        # Keep the commit check (and this act's approval) for it.
                        self._agent_navigation_until = time.monotonic() + 5
                    else:
                        self._agent_navigation_until = 0.0
                        self._commit_navigation_origins.clear()
                    self._request_finished()
        finally:
            self._dispose()
            while True:
                try:
                    request = self._requests.get_nowait()
                    request.future.set_exception(BrowserRuntimeError("closed"))
                    self._request_finished()
                except queue.Empty:
                    break

    @staticmethod
    def _empty_snapshot():
        return {'ok': True, 'status': 'no_target', 'page_id': None, 'snapshot_id': None,
                'url': 'about:blank', 'title': '', 'text': '', 'controls': []}

    def _navigation_destination(self, url):
        destination = self._validate_url(url)
        navigation = {'type': 'navigate', 'url': destination, 'snapshot_id': 'direct-navigation'}
        policy = classify_action(navigation, {'snapshot_id': 'direct-navigation',
                                             'url': 'about:blank', 'controls': []})
        if policy.get('decision') != 'allow':
            code = 'manual_required' if policy.get('decision') in ('manual', 'confirm') else 'denied'
            raise BrowserRuntimeError(code, policy.get('reason'))
        return destination

    def _new_tab(self, request):
        # Validate before opening Chrome or creating any page. Only this fixed
        # operation permits about:blank; all other URLs keep normal safeguards.
        destination = ('about:blank' if request.arguments in (None, '', 'about:blank')
                       else self._navigation_destination(request.arguments))
        self._check(request)
        connected = self._connection_available()
        previous = self._page if connected else None
        if previous is not None and previous.is_closed():
            previous = None
        page = None
        try:
            if connected:
                if len(self._open_pages()) >= 24 and not self._close_idle_tab(request):
                    raise BrowserRuntimeError('tab_limit', '열린 Ina 작업 탭을 먼저 닫아 주세요.')
                page = self._context.new_page()
                self._register_page(page)
            else:
                # A new extension connection already supplies one client-owned
                # blank tab. It is the requested new tab, not a spare to abandon.
                self._ensure_browser(create=True)
                page = self._page
            self._check(request)
            if page is None or page.is_closed():
                raise BrowserRuntimeError('tab_not_verified')
            page.bring_to_front()
            self._check(request)
            self._invalidate()
            self._blocked_navigation = False
            result = (self._snapshot(request) if destination == 'about:blank'
                      else self._navigate(request, destination))
            self._check(request)
            if self._page is not page or page.is_closed() or result.get('page_id') != self._page_ids.get(page):
                raise BrowserRuntimeError('tab_not_verified')
            if destination == 'about:blank' and result.get('url') != 'about:blank':
                raise BrowserRuntimeError('tab_not_verified')
            result['status'] = 'tab_opened'
            return result
        except Exception:
            # Roll back only the tab created by this request. Inherited personal
            # tabs and the previous task tab are never closed or navigated.
            if page is not None:
                try:
                    if not page.is_closed():
                        page.close()
                    if page.is_closed():
                        self._page_closed(page)
                except Exception:
                    pass
            self._page = None
            if previous is not None:
                try:
                    if not previous.is_closed():
                        self._page = previous
                        previous.bring_to_front()
                except Exception:
                    pass
            self._blocked_navigation = False
            self._invalidate()
            raise

    def _close_idle_tab(self, request):
        """Make room by closing the oldest Ina tab that plays nothing.

        Jobs leave their tabs open for the user, so without this the limit was
        reached some day and every later browser job failed.
        """
        deadline = time.monotonic() + 5
        for page in self._open_pages():
            self._check(request)
            if page is self._page:
                continue
            if time.monotonic() >= deadline:
                break
            try:
                states = [frame.locator('html').evaluate(
                    MEDIA_CONTROL_SCRIPT, {'action': 'get_media_volume', 'limit': 64}, timeout=1000)
                    for frame in list(page.frames)[:MAX_MEDIA_FRAMES]]
                if any(level.get('paused') is not True for state in states for level in state['media_levels']):
                    continue
                page.close(run_before_unload=False)
                if page.is_closed():
                    self._page_closed(page)
                    return True
            except BrowserRuntimeError:
                raise
            except Exception:
                continue    # a page that cannot be read is left alone
        return False

    def _connection_available(self):
        if self._context is None or self._connection_dead:
            return False
        if self._attached and self._browser is not None:
            try:
                if self._browser.is_connected() is False:
                    self._connection_lost(self._browser)
                    return False
            except Exception:
                self._connection_lost(self._browser)
                return False
        return True

    def _ensure_browser(self, *, create=False):
        if self._browser_cancelled():
            raise BrowserRuntimeError('cancelled')
        if self._context is not None:
            connected = self._connection_available()
            try:
                if connected and self._page is not None and not self._page.is_closed():
                    return True
                if self._page is not None:
                    self._page_closed(self._page)
                if not create:
                    return False
                if connected:
                    self._page = self._context.new_page()
                    self._register_page(self._page)
                    return True
                self._dispose()
            except Exception:
                if not create:
                    self._connection_dead = True
                    self._invalidate()
                    return False
                self._dispose()
        if not create:
            return False
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise BrowserRuntimeError("browser_unavailable", "Playwright is not installed.") from None
        try:
            mode = self.settings.get('browser_mode', 'chrome_profile')
            if mode not in ('chrome_profile', 'chrome_extension', 'isolated'):
                raise BrowserRuntimeError('browser_unavailable', 'Unsupported browser mode.')
            if self._browser_cancelled():
                raise BrowserRuntimeError('cancelled')
            self._attached = mode in ('chrome_profile', 'chrome_extension')
            if self._attached:
                profile = profile_from_settings(self.settings)
                self._owned_pages = set()
                if mode == 'chrome_extension':
                    self._extension_bridge = ExtensionBridge(profile, root=PROJECT_DIR,
                        background=self.settings.get('browser_extension_background') is True)
                    endpoint = self._extension_bridge.start(cancelled=self._browser_cancelled)
                    self._playwright = sync_playwright().start()
                    self._browser = self._playwright.chromium.connect(endpoint, timeout=5000)
                else:
                    self._playwright = sync_playwright().start()
                    self._browser = self._connect_profile(profile)
                self._connection_dead = False
                attached_browser = self._browser
                self._browser.on('disconnected', lambda *args: self._connection_lost(attached_browser))
                contexts = self._browser.contexts
                if not contexts:
                    raise ChromeProfileError('chrome_profile_verification_failed')
                self._context = contexts[0]
                attached_context = self._context
                self._context.on('close', lambda *args: self._context_lost(attached_context))
                if mode == 'chrome_extension':
                    # The official profile-specific token and explicit profile
                    # directory bind this session. Extensions cannot debug the
                    # restricted chrome://version verification page. Token
                    # connections start with a new client-owned blank tab.
                    self._page = next((page for page in self._context.pages
                                       if not page.is_closed() and page.url == 'about:blank'), None)
                    if self._page is None:
                        self._page = self._context.new_page()
                else:
                    self._page = verify_context_profile(self._context, profile,
                        cancelled=self._browser_cancelled)
                self._register_page(self._page)
                if self._browser_cancelled():
                    raise BrowserRuntimeError('cancelled')
            else:
                # Explicit isolated mode is useful for tests; production never
                # silently falls back to a new profile when attachment fails.
                self.profile_dir.mkdir(parents=True, exist_ok=True)
                self._playwright = sync_playwright().start()
                self._context = self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir), channel="chrome",
                    headless=self.settings.get("browser_headless") is True,
                    viewport={"width": 1280, "height": 850}, accept_downloads=False,
                    service_workers="block", timeout=15000,
                )
                self._connection_dead = False
                attached_context = self._context
                self._context.on('close', lambda *args: self._context_lost(attached_context))
                self._context.set_default_timeout(4000)
                self._context.set_default_navigation_timeout(self._navigation_timeout)
                self._context.route("**/*", self._route)
                if hasattr(self._context, "route_web_socket"):
                    self._context.route_web_socket("**/*", self._websocket)
                self._context.on("page", self._register_page)
                pages = self._context.pages
                for page in pages:
                    self._register_page(page)
                if not pages:
                    self._page = self._context.new_page()
                    self._register_page(self._page)
            return True
        except ChromeProfileError as error:
            self._dispose()
            message = ('이근 Chrome 프로필에 Playwright 확장을 설치하고 로컬 Chrome 연결 설정에서 토큰을 등록해 주세요.'
                       if error.code.startswith('chrome_extension_') else
                       'Chrome의 선택한 프로필과 원격 디버깅 연결 허용을 확인해 주세요.')
            raise BrowserRuntimeError(error.code, message) from None
        except BrowserRuntimeError:
            self._dispose()
            raise
        except Exception:
            self._dispose()
            raise BrowserRuntimeError("browser_unavailable", "Could not connect to the selected Chrome profile.") from None

    def _connect_profile(self, profile):
        """An explicit task may reopen the same profile once, never reconfigure it."""
        launched = False
        deadline = time.monotonic() + 24

        def connect(endpoint):
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                raise ChromeProfileError('chrome_connection_approval_required')
            return self._playwright.chromium.connect_over_cdp(
                endpoint, no_defaults=True, timeout=min(15000, remaining_ms))

        def wait_endpoint():
            return wait_for_chrome_endpoint(profile, timeout=min(8, max(0, deadline - time.monotonic())),
                                             cancelled=self._browser_cancelled)

        try:
            endpoint = chrome_cdp_endpoint(profile)
        except ChromeProfileError as error:
            if error.code != 'chrome_remote_debugging_required':
                raise
            launch_chrome_profile(profile, 'about:blank', cancelled=self._browser_cancelled)
            launched = True
            endpoint = wait_endpoint()
        if self._browser_cancelled():
            raise BrowserRuntimeError('cancelled')
        try:
            return connect(endpoint)
        except Exception:
            if self._browser_cancelled():
                raise BrowserRuntimeError('cancelled') from None
            # A listening endpoint may be awaiting the user's Chrome approval.
            # Reopening/retrying it would create duplicate requests and tabs.
            if launched or chrome_endpoint_is_listening(endpoint):
                raise ChromeProfileError('chrome_connection_approval_required') from None
            if time.monotonic() >= deadline:
                raise ChromeProfileError('chrome_connection_approval_required') from None
            launch_chrome_profile(profile, 'about:blank', cancelled=self._browser_cancelled)
            endpoint = wait_endpoint()
            if self._browser_cancelled():
                raise BrowserRuntimeError('cancelled')
            try:
                return connect(endpoint)
            except Exception:
                if self._browser_cancelled():
                    raise BrowserRuntimeError('cancelled') from None
                raise ChromeProfileError('chrome_connection_approval_required') from None

    def _connection_lost(self, browser):
        if browser is not self._browser:
            return
        self._connection_dead = True
        self._page = None
        if self._owned_pages is not None:
            self._owned_pages.clear()
        self._page_ids.clear()
        self._openers.clear()
        self._redirect_guards.clear()
        self._blocked_navigation = False
        self._invalidate()

    def _context_lost(self, context):
        if context is self._context:
            self._connection_lost(self._browser)

    def _page_closed(self, page):
        if self._owned_pages is not None:
            self._owned_pages.discard(page)
        self._page_ids.pop(page, None)
        self._redirect_guards.pop(page, None)
        opener = self._openers.pop(page, None)
        if page is self._page:
            # A popup that closes itself hands back to the page that opened it.
            self._page = opener if opener in self._page_ids and not opener.is_closed() else None
            self._blocked_navigation = False
            self._invalidate()

    def _open_pages(self):
        """Task pages still open, oldest first."""
        pages = self._context.pages if self._owned_pages is None else self._owned_pages
        order = {page: index for index, page in enumerate(self._page_ids)}
        return sorted((page for page in pages if not page.is_closed()),
                      key=lambda page: order.get(page, len(order)))

    def _browser_cancelled(self):
        if self._closing.is_set():
            return True
        request = self._current_request
        return request is not None and (request.stop.is_set() or
               (request.cancelled is not None and request.cancelled()))

    def _control(self, request):
        action, target = request.arguments['action'], request.arguments['target']
        volume_action = action in ('get_media_volume', 'set_media_volume')
        result = {'ok': False, 'status': 'no_target', 'action': action, 'target': target,
                  'matched_tabs': 0, 'affected_tabs': 0, 'media_count': 0, 'verified': 0,
                  'failed': 0, 'truncated': False, 'remaining_tabs': 0}
        if volume_action:
            result['media_levels'] = []
        self._check(request)
        if not self._connection_available():
            return result
        pages = self._open_pages()
        result['remaining_tabs'] = len(pages)
        # "음악 꺼줘" after a later task opened its own tab means the tab that
        # plays, so look from the current tab back to the most recent others.
        # Only the tab that answers the request counts towards the result.
        first_with_media = target == 'current' and action != 'close_tab'
        counts, chosen = ('affected_tabs', 'media_count', 'verified', 'failed', 'truncated'), None
        if first_with_media:
            selected = [page for page in pages if page is self._page]
            selected += [page for page in reversed(pages) if page is not self._page]
        elif target == 'current':
            selected = [self._page] if self._page in pages else []
        elif target == 'blank_current':
            selected = [self._page] if self._page in pages and self._page.url == 'about:blank' else []
        elif target == 'youtube':
            selected = [page for page in pages if _youtube_url(page.url)]
        elif target == 'replaced_youtube':
            current = self._page if self._page in pages and _youtube_url(self._page.url) else None
            selected = [] if current is None else [
                page for page in pages if page is not current and _youtube_url(page.url)]
        else:
            selected = pages
        result['matched_tabs'] = min(1, len(selected)) if first_with_media else len(selected)
        result['truncated'] = len(selected) > 24
        deadline = time.monotonic() + 8
        if not selected:
            return result
        self._invalidate()
        for tab_index, page in enumerate(selected[:24]):
            self._check(request)
            if time.monotonic() >= deadline:
                result['truncated'] = True
                break
            if action == 'close_tab':
                try:
                    # This tab belongs to our dedicated context. Do not close
                    # the context, other tabs, or any external Chrome process.
                    page.close(run_before_unload=False)
                    self._check(request)
                    if page.is_closed():
                        result['affected_tabs'] += 1
                        result['verified'] += 1
                    else:
                        result['failed'] += 1
                except BrowserRuntimeError:
                    raise
                except Exception:
                    result['failed'] += 1
                continue
            if first_with_media:
                result.update(dict.fromkeys(counts[:-1], 0), truncated=False)
                if volume_action:
                    result['media_levels'] = []
            frames = list(page.frames)
            result['truncated'] |= len(frames) > MAX_MEDIA_FRAMES
            tab_has_media = tab_changed = False
            for frame_index, frame in enumerate(frames[:MAX_MEDIA_FRAMES]):
                self._check(request)
                if time.monotonic() >= deadline:
                    result['truncated'] = True
                    break
                try:
                    limit = min(64, 128 - len(result['media_levels'])) if volume_action else 64
                    if limit <= 0:
                        result['truncated'] = True
                        break
                    options = dict(request.arguments, limit=limit)
                    observed = frame.locator('html').evaluate(MEDIA_CONTROL_SCRIPT,
                        options, timeout=1000)
                    self._check(request)
                    if action == 'resume_media' and isinstance(observed, dict) and observed.get('changed'):
                        observed = self._playback_started(frame, page, options, observed)
                    valid = isinstance(observed, dict) and all(
                        type(observed.get(key)) is int and 0 <= observed[key] <= 64
                        for key in ('media_count', 'verified', 'changed', 'failed'))
                    if (not valid or type(observed.get('truncated')) is not bool
                            or observed['verified'] > observed['media_count']):
                        raise ValueError('Invalid media state')
                    if volume_action:
                        levels = observed.get('media_levels')
                        if not isinstance(levels, list) or len(levels) != observed['media_count'] or len(levels) > limit:
                            raise ValueError('Invalid volume readback')
                        for index, level in enumerate(levels):
                            if (not isinstance(level, dict) or type(level.get('media_index')) is not int
                                    or level['media_index'] != index
                                    or type(level.get('percent')) not in (int, float)
                                    or not 0 <= level['percent'] <= 100
                                    or type(level.get('muted')) is not bool or type(level.get('paused')) is not bool
                                    or type(level.get('verified')) is not bool
                                    or (level.get('requested_percent') is not None and (
                                        type(level['requested_percent']) not in (int, float)
                                        or not 0 <= level['requested_percent'] <= 100))):
                                raise ValueError('Invalid volume readback')
                        if sum(level['verified'] for level in levels) != observed['verified']:
                            raise ValueError('Unconfirmed volume readback')
                        result['media_levels'].extend(dict(tab_index=tab_index, frame_index=frame_index,
                            **{key: level.get(key) for key in ('media_index', 'percent', 'muted', 'paused',
                                                             'requested_percent', 'verified')}) for level in levels)
                    result['media_count'] += observed['media_count']
                    result['verified'] += observed['verified']
                    result['failed'] += observed['failed']
                    result['truncated'] |= observed['truncated']
                    tab_has_media |= observed['media_count'] > 0
                    tab_changed |= observed['changed'] > 0
                except BrowserRuntimeError:
                    raise
                except Exception:
                    result['failed'] += 1
            result['affected_tabs'] += int(tab_has_media)
            if first_with_media:
                if chosen is None or tab_changed or tab_has_media and not chosen['affected_tabs']:
                    chosen = {key: result[key] for key in (*counts, *(['media_levels'] if volume_action else []))}
                # A silent video here does not answer "stop the music".
                if tab_has_media and (action != 'pause_media' or tab_changed):
                    break
        if chosen is not None:
            result.update(chosen)
        self._check(request)
        remaining = self._open_pages()
        result['remaining_tabs'] = len(remaining)
        if self._page not in remaining:
            self._page = remaining[-1] if remaining else None
        expected = result['matched_tabs'] if action == 'close_tab' else result['media_count']
        if not expected and not result['failed'] and not result['truncated']:
            return result
        result['ok'] = (expected > 0 and result['verified'] == expected
                        and result['failed'] == 0 and not result['truncated'])
        if result['ok']:
            result['status'] = {'pause_media': 'media_paused', 'resume_media': 'media_playing',
                                'close_tab': 'tabs_closed', 'get_media_volume': 'media_volume_observed',
                                'set_media_volume': 'media_volume_set'}[action]
        else:
            result['status'] = 'partial' if result['verified'] else 'control_failed'
        return result

    @staticmethod
    def _playback_started(frame, page, options, observed):
        # play() is refused asynchronously, so look again after a moment.
        page.wait_for_timeout(300)
        states = frame.locator('html').evaluate(
            MEDIA_CONTROL_SCRIPT, dict(options, action='get_media_volume'), timeout=1000)
        playing = sum(level.get('paused') is False for level in states['media_levels'])
        return dict(observed, media_count=states['media_count'], verified=playing)

    def _register_page(self, page, opener=None):
        if self._attached:
            if page in self._owned_pages:
                return
            self._owned_pages.add(page)
            # Default context belongs to the user. Policies apply only to Ina
            # pages and their popups, never inherited tabs or context defaults.
            page.set_default_timeout(4000)
            page.set_default_navigation_timeout(self._navigation_timeout)
            page.route("**/*", self._route)
            if hasattr(page, 'route_web_socket'):
                page.route_web_socket("**/*", self._websocket)
            page.on('popup', lambda popup: self._register_page(popup, page))
        self._guard_redirects(page)
        self._page = page
        self._page_ids.setdefault(page, uuid.uuid4().hex)
        if opener is not None:
            self._openers[page] = opener
        self._blocked_navigation = False
        self._invalidate()
        page.on('close', lambda *args: self._page_closed(page))
        page.on("download", lambda download: self._event(download.cancel))
        page.on("filechooser", lambda chooser: self._event(chooser.set_files, []))
        page.on("dialog", lambda dialog: self._event(dialog.dismiss))
        page.on("framenavigated", lambda frame: self._navigated(page, frame))

    def _guard_redirects(self, page):
        # Playwright never calls a route handler for a redirect hop, so _route
        # only sees the first URL of a chain. A second CDP session pauses every
        # request of this page and validates each hop before Chrome sends it.
        if page in self._redirect_guards or self.settings.get('browser_redirect_guard', True) is not True:
            return
        try:
            session = page.context.new_cdp_session(page)
            main_frame = session.send('Page.getFrameTree')['frameTree']['frame']['id']
            if not isinstance(main_frame, str):
                raise ValueError('frame id')
            session.on('Fetch.requestPaused',
                       lambda event: self._redirect_paused(session, main_frame, event))
            session.send('Fetch.enable', {'patterns': [{'urlPattern': '*'}]})
        except Exception:
            # The Chrome extension transport refuses a second session ("Not
            # allowed"), so hops cannot be stopped before they are sent there.
            # Watch them instead: a hop that fails the checks marks the page
            # blocked, so it is never read and the task stops and reports it.
            try:
                page.on('request', lambda request: self._redirect_observed(page, request))
            except Exception:
                pass
            return
        self._redirect_guards[page] = session

    def _redirect_observed(self, page, request):
        try:
            if request.redirected_from is None or not request.is_navigation_request():
                return
            main = request.frame == page.main_frame
            try:
                self._check_request_url(request.url, True)
            except Exception:
                if main:
                    self._blocked_navigation = True
        except Exception:
            pass

    def _redirect_paused(self, session, main_frame, event):
        blocked = False
        try:
            if event.get('redirectedRequestId'):
                navigation = event.get('resourceType') == 'Document'
                try:
                    if self._closing.is_set():
                        raise BrowserRuntimeError('cancelled')
                    self._check_request_url((event.get('request') or {}).get('url'), navigation)
                except Exception:
                    # Fail closed: an unverifiable hop is never sent.
                    blocked = True
                    if navigation and event.get('frameId') == main_frame:
                        self._blocked_navigation = True
        except Exception:
            blocked = True
        try:
            if blocked:
                session.send('Fetch.failRequest', {'requestId': event['requestId'], 'errorReason': 'BlockedByClient'})
            else:
                session.send('Fetch.continueRequest', {'requestId': event['requestId']})
        except Exception:
            pass  # The page or request is already gone.

    def _pump_events(self):
        # Sync Playwright dispatches route/popup/dialog callbacks while an API
        # call is running. Keep manual login/XHR working between voice turns.
        if not self._connection_available():
            if self._context is not None:
                # Chrome was closed: end the driver and relay processes too.
                self._dispose()
            return
        try:
            page = self._page
            if page is None or page.is_closed():
                page = next(iter(self._open_pages()), None)
            if page is not None:
                page.wait_for_timeout(25)
        except Exception:
            pass

    @staticmethod
    def _event(callback, *arguments):
        try:
            callback(*arguments)
        except Exception:
            pass

    def _navigated(self, page, frame):
        if frame == page.main_frame:
            self._invalidate()
        url = frame.url
        # Chrome commits its own error page after a blocked or failed request.
        # It is never read (_snapshot validates the page URL); closing the tab
        # here raced with, and aborted, the next navigation.
        if url == "about:blank" or url.startswith("chrome-error://"):
            return
        try:
            self._validate_url(url)
        except (BrowserSafetyError, BrowserRuntimeError) as error:
            # A data/file/protocol page is never inspected or sent to the model.
            # An embedded frame (srcdoc/blob/ad iframe) is skipped by _snapshot
            # instead, so it must not make the whole page unobservable. Nor is a
            # playing tab closed because one DNS lookup failed: _snapshot checks
            # the address again before it reads anything.
            if frame == page.main_frame and str(error) in ('unsupported_url_scheme', 'non_public_url'):
                self._blocked_navigation = True
                self._event(page.close)

    def _resolve(self, host, port, **kwargs):
        key = (host, port, tuple(sorted(kwargs.items())))
        cached = self._dns_cache.get(key)
        # A page may ask for a dead tracker dozens of times; a failed lookup is
        # remembered too, only shortly so a lost connection recovers at once.
        if cached and time.monotonic()-cached[0] < (20 if cached[1] else 5):
            addresses = cached[1]
        else:
            try:
                addresses = socket.getaddrinfo(host, port, **kwargs)
            except OSError:
                addresses = None
            if len(self._dns_cache) >= 128:
                self._dns_cache.clear()
            self._dns_cache[key] = (time.monotonic(), addresses)
        if not addresses:
            raise socket.gaierror('Host lookup failed')
        return addresses

    def _validate_url(self, url, *, resource=False):
        # Cache only successful exact URLs briefly; redirects/new resource URLs
        # still pass through the shared validator and public-DNS check.
        if not isinstance(url, str):
            raise BrowserRuntimeError("denied", "A public website URL is required.")
        # Bundled scripts can legitimately have multi-kilobyte public URLs.
        # Keep navigation strict, and never reuse a resource validation for it.
        key = (url, bool(resource))
        cached = self._network_cache.get(key)
        if cached and time.monotonic()-cached[0] < 20:
            return cached[1]
        result = validate_public_url(url, resolver=self._resolve,
                                     max_length=RESOURCE_URL_LIMIT if resource else NAVIGATION_URL_LIMIT)
        if len(self._network_cache) >= 256:
            self._network_cache.clear()
        self._network_cache[key] = (time.monotonic(), result)
        return result

    def _check_request_url(self, url, navigation):
        # Shared by the first hop (_route) and every redirect hop.
        self._validate_url(url, resource=not navigation)
        delayed = time.monotonic() < self._agent_navigation_until
        if not self._agent_navigation and not delayed:
            self._commit_navigation_origins.clear()
        if (self._agent_navigation or delayed) and navigation:
            action = {"type": "navigate", "snapshot_id": "network-navigation", "url": url}
            policy = classify_action(action, {"snapshot_id": "network-navigation", "url": "about:blank", "controls": []})
            parsed = urlsplit(url)
            origin = (parsed.scheme, parsed.netloc)
            if policy.get("decision") != "allow" and origin not in self._commit_navigation_origins:
                raise BrowserRuntimeError("approval_required", "Unapproved commit navigation was blocked.")

    def _route(self, route):
        try:
            if self._closing.is_set():
                route.abort("aborted")
                return
            self._check_request_url(route.request.url, route.request.is_navigation_request())
        except (BrowserSafetyError, BrowserRuntimeError):
            if route.request.is_navigation_request() and self._main_frame_request(route.request):
                self._blocked_navigation = True
            route.abort("blockedbyclient")
        else:
            route.continue_()

    @staticmethod
    def _main_frame_request(request):
        # Blocked iframe documents are aborted but do not poison the page.
        try:
            return request.frame.parent_frame is None
        except Exception:
            return True

    def _websocket(self, route):
        parsed = urlsplit(route.url)
        if parsed.scheme not in ("ws", "wss"):
            route.close()
            return
        candidate = urlunsplit(("https" if parsed.scheme == "wss" else "http", parsed.netloc, parsed.path, parsed.query, ""))
        try:
            self._validate_url(candidate, resource=True)
        except (BrowserSafetyError, BrowserRuntimeError):
            route.close()
        else:
            route.connect_to_server()

    def _invalidate(self):
        self._last_snapshot = None
        self._observed_url = None
        self._observed_frames = ()
        self._refs.clear()

    def _settle(self):
        # Let Chrome finish committing the error page of a failed load so it
        # cannot interrupt the next navigation of this tab.
        try:
            self._page.wait_for_timeout(300)
        except Exception:
            pass

    def _navigate(self, request, destination):
        previous_url = self._page.url
        try:
            try:
                self._page.goto(destination, wait_until="domcontentloaded", timeout=self._navigation_timeout)
            except Exception as error:
                # The error page of a just-blocked or failed load can commit
                # late and cancel this new navigation once; it does not recur.
                if "interrupted by another navigation" not in str(error) or self._blocked_navigation:
                    raise
                self._check(request)
                self._settle()
                self._page.goto(destination, wait_until="domcontentloaded", timeout=self._navigation_timeout)
        except Exception as error:
            self._check(request)
            if self._blocked_navigation:
                self._settle()
                raise BrowserRuntimeError("denied", "A private or unsupported navigation was blocked.") from None
            if "timeout" not in type(error).__name__.lower():
                self._settle()
                raise
            current_url = self._page.url
            if current_url in ('', 'about:blank') or (current_url == previous_url and current_url != destination):
                raise
            result = self._snapshot(request)
            if not result['text'].strip() and not result['controls']:
                raise
            result['load_status'] = 'partial'
            return result
        self._check(request)
        return self._snapshot(request)

    def _public_values(self, frame, controls, url, title):
        allowed = [item for item in controls if _public_value_allowed(item, url, title)]
        if not allowed:
            return {}
        values = frame.evaluate(_PUBLIC_VALUES_SCRIPT, [
            {'id': item['id'], 'expected': {key: value for key, value in item.items()
                                          if key not in ('id', 'frame_url', 'value')}} for item in allowed])
        if not isinstance(values, dict):
            return {}
        identifiers = {item['id'] for item in allowed}
        return {identifier: value[:512] for identifier, value in values.items()
                if identifier in identifiers and isinstance(value, str)}

    def _snapshot(self, request):
        # A page that is still loading swaps frames underneath the read
        # ("Frame was detached", destroyed execution context). That is not a
        # blocked or broken page: wait briefly and read it again.
        for attempt in range(3):
            try:
                return self._snapshot_once(request)
            except BrowserSafetyError:
                raise
            except Exception as error:
                # "stale" here means the URL changed mid-read (a site redirect
                # or in-page navigation), which the next read simply follows.
                if isinstance(error, BrowserRuntimeError) and error.code != 'stale':
                    raise
                self._check(request)
                if attempt == 2 or self._page is None or self._page.is_closed():
                    raise
                self._settle()

    def _snapshot_once(self, request):
        self._check(request)
        if self._blocked_navigation:
            raise BrowserRuntimeError("denied", "A private or unsupported navigation was blocked.")
        if self._page.is_closed():
            raise BrowserRuntimeError("browser_unavailable", "The task browser page is closed.")
        url = self._page.url
        if url != "about:blank":
            self._validate_url(url)
        snapshot_id = uuid.uuid4().hex
        title = self._page.title()[:240]
        controls, chunks, refs, observed_frames = [], [], {}, []
        remaining = MAX_TEXT
        for index, frame in enumerate(self._page.frames[:5]):
            self._check(request)
            if frame.url != "about:blank":
                try:
                    self._validate_url(frame.url)
                except (BrowserSafetyError, BrowserRuntimeError):
                    if index == 0:
                        raise
                    # Never read a srcdoc/data/blob/private embedded frame, but
                    # keep the rest of the page observable.
                    continue
            observed_frames.append((frame, frame.url))
            data = frame.evaluate(_SNAPSHOT_SCRIPT, {
                "prefix": snapshot_id+"-"+str(index), "limit": MAX_CONTROLS-len(controls), "textLimit": remaining,
            })
            if not isinstance(data, dict) or not isinstance(data.get("controls"), list):
                raise BrowserRuntimeError("browser_error", "Page observation was invalid.")
            text = str(data.get("text") or "")[:remaining]
            chunks.append(text)
            remaining = max(0, remaining-len(text)-1)
            for item in data["controls"][:MAX_CONTROLS-len(controls)]:
                control = dict(item)
                control["frame_url"] = frame.url
                identifier = control["id"]
                if (not isinstance(identifier, str)
                        or not re.fullmatch(re.escape(snapshot_id)+"-"+str(index)+r"-\d{1,3}", identifier)):
                    raise BrowserRuntimeError("browser_error", "Page control reference was invalid.")
                controls.append(control)
                refs[identifier] = (frame, deepcopy(control))
            frame_controls = [item for item in controls if refs[item['id']][0] is frame]
            for identifier, value in self._public_values(frame, frame_controls, url, title).items():
                refs[identifier][1]['value'] = value
                next(item for item in frame_controls if item['id'] == identifier)['value'] = value
            if len(controls) >= MAX_CONTROLS:
                break
        self._check(request)
        if self._page.url != url:
            raise BrowserRuntimeError("stale", "Page changed while it was being observed.")
        snapshot = {"ok": True, "status": "ready", "snapshot_id": snapshot_id, "url": url,
                    "page_id": self._page_ids.get(self._page),
                    "title": title, "text": "\n".join(chunks)[:MAX_TEXT], "controls": controls}
        self._last_snapshot, self._refs, self._observed_url = deepcopy(snapshot), refs, url
        self._observed_frames = tuple(observed_frames)
        return snapshot

    def _check_confirmation_context(self, request, snapshot):
        # Native approval can remain open while a price or itinerary updates.
        # Re-read the exact visible context originally offered for review,
        # without replacing the observed control IDs bound to the token.
        chunks, remaining = [], MAX_TEXT
        for frame, expected_url in self._observed_frames:
            self._check(request)
            if frame not in self._page.frames or frame.url != expected_url:
                raise BrowserRuntimeError("stale", "The reviewed page changed.")
            data = frame.evaluate(_SNAPSHOT_SCRIPT, {"prefix": "review", "limit": 0, "textLimit": remaining})
            text = str(data.get("text") or "")[:remaining]
            chunks.append(text)
            remaining = max(0, remaining-len(text)-1)
            observed_controls = [item for known_frame, item in self._refs.values() if known_frame is frame]
            expected_values = {item['id']: item['value'] for item in observed_controls if 'value' in item}
            if self._public_values(frame, observed_controls, snapshot['url'], snapshot['title']) != expected_values:
                self._invalidate()
                raise BrowserRuntimeError('stale', 'The reviewed search or itinerary selection changed.')
        if (self._page.url != snapshot["url"] or self._page.title()[:240] != snapshot["title"]
                or "\n".join(chunks)[:MAX_TEXT] != snapshot["text"]):
            self._invalidate()
            raise BrowserRuntimeError("stale", "The reviewed page changed; review it again.")

    def _act(self, request):
        action = request.arguments
        if not isinstance(action, dict) or set(action)-{"type", "snapshot_id", "id", "value", "direction", "amount", "seconds"}:
            raise BrowserRuntimeError("denied", "Unsupported browser action fields.")
        kind = action.get("type")
        if kind not in {"click", "fill", "select", "scroll", "back", "wait"}:
            raise BrowserRuntimeError("denied", "Unsupported browser action.")
        snapshot = self._last_snapshot
        if snapshot is None or action.get("snapshot_id") != snapshot["snapshot_id"] or self._page.url != self._observed_url:
            raise BrowserRuntimeError("stale", "Observe the page again before acting.")
        self._validate_url(self._page.url) if self._page.url != "about:blank" else None
        target = None
        if kind in ("click", "fill", "select"):
            identifier = action.get("id")
            if not isinstance(identifier, str) or identifier not in self._refs:
                raise BrowserRuntimeError("stale", "The requested control was not observed.")
            frame, observed = self._refs[identifier]
            target = frame.locator('[data-ina-ref="'+identifier+'"]')
            if target.count() != 1:
                raise BrowserRuntimeError("stale", "The observed control changed.")
            current = target.evaluate(_METADATA, timeout=3000)
            expected = {key: value for key, value in observed.items() if key not in ("id", "frame_url", "value")}
            if current != expected or current.get("disabled"):
                raise BrowserRuntimeError("stale", "The observed control changed or is disabled.")
        if kind in ("fill", "select"):
            value = action.get("value")
            if not isinstance(value, str) or len(value) > 2048 or "\x00" in value:
                raise BrowserRuntimeError("denied", "Input text is invalid or too long.")
            if kind == "select" and value not in {item["value"] for item in current.get("options", []) if not item.get("disabled")}:
                raise BrowserRuntimeError("stale", "Select an option from the current observation.")
        policy = classify_action(action, snapshot)
        decision = policy.get("decision", "deny")
        if decision == "manual":
            raise BrowserRuntimeError("manual_required", policy.get("summary") or policy.get("reason"))
        if decision == "deny":
            raise BrowserRuntimeError("denied", policy.get("reason"))
        if decision == "confirm":
            if request.approval_token is not None:
                self._check_confirmation_context(request, snapshot)
            if self.approval_gate is None or not self.approval_gate.consume(
                    request.approval_token, snapshot["url"], snapshot["snapshot_id"], action):
                raise BrowserRuntimeError("approval_required", policy.get("summary") or policy.get("reason"))
            for candidate in (snapshot["url"], observed.get("href"), observed.get("form_action")):
                if isinstance(candidate, str) and candidate:
                    parsed = urlsplit(candidate)
                    if parsed.scheme in ("http", "https"):
                        self._commit_navigation_origins.add((parsed.scheme, parsed.netloc))
        elif decision != "allow":
            raise BrowserRuntimeError("denied")
        self._check(request)
        self._blocked_navigation = False
        self._invalidate()
        if kind == "click":
            target.click(timeout=4000)
        elif kind == "fill":
            target.fill(action["value"], timeout=4000)
        elif kind == "select":
            target.select_option(value=action["value"], timeout=4000)
        elif kind == "scroll":
            amount = action.get("amount", 600)
            if isinstance(amount, bool) or not isinstance(amount, int) or not 1 <= amount <= 2000 or action.get("direction") not in ("up", "down"):
                raise BrowserRuntimeError("denied", "Invalid scroll amount or direction.")
            self._page.mouse.wheel(0, amount*(1 if action["direction"] == "down" else -1))
        elif kind == "back":
            self._page.go_back(wait_until="domcontentloaded", timeout=self._navigation_timeout)
        else:
            seconds = action.get("seconds", .5)
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 0 <= seconds <= 2:
                raise BrowserRuntimeError("denied", "Invalid wait duration.")
            until = time.monotonic()+seconds
            while time.monotonic() < until:
                self._check(request)
                self._page.wait_for_timeout(min(50, max(1, round((until-time.monotonic())*1000))))
        self._check(request)
        return self._snapshot(request)

    def _dispose(self):
        if self._attached:
            for page in tuple(self._owned_pages or ()):
                try:
                    if not page.is_closed():
                        page.close()
                except Exception:
                    pass
        elif self._context is not None:
            try:
                self._context.close()
            except Exception:
                pass
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
        if self._extension_bridge is not None:
            self._extension_bridge.stop()
            self._extension_bridge = None
        self._context = self._playwright = self._page = None
        self._browser = None
        self._owned_pages = None
        self._attached = False
        self._connection_dead = False
        self._page_ids.clear()
        self._openers.clear()
        self._redirect_guards.clear()
        self._blocked_navigation = False
        self._invalidate()
