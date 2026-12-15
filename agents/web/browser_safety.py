"""Observed-action policy and single-use approval for Ina's browser runtime.

Model output cannot grant approval. Tokens are issued only after the native
review callback and are bound to the observed page snapshot and exact action.
"""

from copy import deepcopy
import hashlib
import ipaddress
import json
import math
import re
import secrets
import socket
import threading
import time
from urllib.parse import parse_qsl, unquote, urljoin, urlsplit, urlunsplit


class BrowserSafetyError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


# Real sign-in and search addresses exceed 2048 characters.
NAVIGATION_URL_LIMIT = 8192


def _url_parts(url, *, max_length=NAVIGATION_URL_LIMIT):
    if type(max_length) is not int or not 1 <= max_length <= 65536:
        raise BrowserSafetyError('invalid_url_limit')
    if (not isinstance(url, str) or not 1 <= len(url) <= max_length
            or any(ord(char) <= 32 or ord(char) == 127 for char in url)
            or '\\' in url):
        raise BrowserSafetyError('invalid_url')
    try:
        parsed = urlsplit(url)
        if parsed.scheme.lower() not in ('http', 'https'):
            raise BrowserSafetyError('unsupported_url_scheme')
        if parsed.username is not None or parsed.password is not None:
            raise BrowserSafetyError('url_credentials_forbidden')
        host = parsed.hostname
        if not host or '%' in host:
            raise BrowserSafetyError('invalid_url_host')
        host = host.rstrip('.').encode('idna').decode('ascii').lower()
        port = parsed.port
        if port is not None and not 1 <= port <= 65535:
            raise BrowserSafetyError('invalid_url_port')
    except (ValueError, UnicodeError) as error:
        if isinstance(error, BrowserSafetyError):
            raise
        raise BrowserSafetyError('invalid_url') from None
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None:
        if not address.is_global:
            raise BrowserSafetyError('non_public_url')
    elif ('.' not in host or host.endswith(('.localhost', '.local', '.internal', '.lan',
                                           '.home', '.test', '.invalid', '.example'))
          or any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', part)
                 for part in host.split('.'))):
        raise BrowserSafetyError('non_public_url')
    authority = '[' + host + ']' if ':' in host else host
    if port is not None and port != (443 if parsed.scheme.lower() == 'https' else 80):
        authority += ':' + str(port)
    normalized = urlunsplit((parsed.scheme.lower(), authority, parsed.path or '/', parsed.query, parsed.fragment))
    return normalized, host, port or (443 if parsed.scheme.lower() == 'https' else 80), address


def validate_public_url(url, *, resolver=None, max_length=NAVIGATION_URL_LIMIT):
    """Accept only HTTP(S) destinations whose DNS answers are all public.

    The runtime must call this for redirects and requests too: validating a starting
    URL does not validate later destinations or pin DNS against subsequent rebinding.
    Only internal resource validation should explicitly raise max_length; action
    and navigation callers keep the default. All other checks apply.
    """
    normalized, host, port, literal = _url_parts(url, max_length=max_length)
    if literal is not None:
        return normalized
    try:
        answers = (resolver or socket.getaddrinfo)(host, port, type=socket.SOCK_STREAM)
        if not answers:
            raise BrowserSafetyError('url_dns_unavailable')
        for answer in answers:
            address = ipaddress.ip_address(answer[4][0])
            if not address.is_global:
                raise BrowserSafetyError('non_public_url')
    except BrowserSafetyError:
        raise
    except (OSError, ValueError, IndexError, TypeError):
        raise BrowserSafetyError('url_dns_unavailable') from None
    return normalized


_ACTION_KEYS = {
    'navigate': {'type', 'snapshot_id', 'url'},
    'click': {'type', 'snapshot_id', 'id'},
    'fill': {'type', 'snapshot_id', 'id', 'value'},
    'select': {'type', 'snapshot_id', 'id', 'value'},
    'scroll': {'type', 'snapshot_id', 'direction', 'amount'},
    'back': {'type', 'snapshot_id'},
    'wait': {'type', 'snapshot_id', 'seconds'},
}
_CREDENTIAL = re.compile(
    r'password|passwd|passcode|one.time.code|\botp\b|\bcvv\b|\bcvc\b|cc.number|cc.csc|cc.exp|'
    r'credit.card|card.number|security.code|api.?key|secret.key|private.key|social.security|'
    r'비밀번호|패스워드|인증번호|인증코드|보안코드|카드번호|카드.유효|주민등록|계좌비밀번호', re.I)
# Whole words: "blog in ...", "design in ..." and "logging" are not a login page.
_LOGIN = re.compile(r'(?<!b)login(?!g)|signin(?!g)|(?<![a-z])(?:log|sign)[ _-]in(?:to)?(?![a-z])|로그인|본인인증', re.I)
_COMMIT = re.compile(
    r'\b(pay|purchase|buy|checkout|order now|place order|book now|confirm booking|reserve|'
    r'send|publish|post|submit|upload|delete|remove|subscribe|donate|transfer|withdraw|confirm)\b|'
    r'결제|구매|주문|예약.?확정|예약.?완료|예약하기|예매|송금|이체|전송|발송|보내기|게시|등록하기|'
    r'제출|업로드|삭제|구독|기부|동의|승인|신청하기|신청.?완료|확정', re.I)
# Complete labels of buttons that commit something. Inside a longer text these
# words say little ("예약 안내", "Book reviews"), so the whole label must match.
_COMMIT_LABEL = re.compile(
    r'(?:바로\s*)?(?:예약|예매|신청|등록|가입|탈퇴|해지|발행|답글)(?:하기)?|회원\s*(?:탈퇴|가입하기)|'
    r'(?:예약|예매|주문|결제|신청|구독)\s*(?:취소|변경)(?:하기)?|'
    r'book|reserve|order|reply|tweet|register|unsubscribe|agree|accept|i agree|join|'
    r'place (?:your |my )?order|check ?out|(?:proceed|continue|go) to (?:payment|checkout)|'
    r'complete (?:my |your )?(?:booking|purchase|order|payment|reservation)|'
    r'cancel (?:my |your )?(?:booking|order|reservation|subscription|membership)|'
    r'delete (?:my )?account|close (?:my )?account', re.I)
# A link is read far more often than it commits: a headline may mention a
# purchase or a subscription. Only a label that is nothing but the act counts.
_COMMIT_LINK = re.compile(
    r'(?:(?:바로|지금|즉시)\s*)?(?:결제|구매|주문|예매|송금|이체|전송|발송|게시|제출|업로드|삭제|구독|기부|동의|승인|확정)(?:\s*(?:하기|확정|완료))?|'
    r'(?:메시지\s*|메일\s*)?보내기|(?:예약|신청)\s*(?:확정|완료|하기)|'
    r'(?:pay|purchase|buy|order|send|publish|post|submit|upload|delete|remove|subscribe|donate|transfer|withdraw|confirm)'
    r'(?: (?:now|it|this|order|booking|reservation|payment|message|post|item|account|all))?', re.I)
_COMMIT_STEP = re.compile(
    r'(?:pay|payment|purchase|buy|checkout|check out|order now|place order|book now|reserve|send|publish|submit|'
    r'upload|delete|remove|subscribe|unsubscribe|donate|transfer|withdraw|confirm|'
    r'결제|구매|주문|예매|송금|이체|전송|발송|제출|업로드|삭제|구독|기부|승인|확정)'
    r'(?: ?(?:now|order|booking|reservation|payment|purchase|cart|form|account|item|message|post|all|confirm|완료|하기))*', re.I)
_DOWNLOAD = re.compile(r'\b(download|export|save file)\b|다운로드|내려받기|파일.?저장|내보내기', re.I)
_SEARCH = re.compile(r'\b(search|query|find|lookup)\b|검색|찾기|조회', re.I)
_FILTER = re.compile(
    r'\b(date|time|sort|filter|destination|departure|arrival|guests|travelers|travellers|'
    r'airports?|origin|from|to|cabin|passengers?|adults?|children|infants?)\b|'
    r'날짜|시간|정렬|필터|출발|도착|목적지|인원|공항|좌석.?등급|성인|소아|유아', re.I)
_PERSONAL = re.compile(
    r'\b(passport|email|e.mail|phone|telephone|mobile|birth|birthday|birthdate|dob|'
    r'address|postcode|postal.code|zip.code|nationality|citizenship|gender|'
    r'first.name|last.name|full.name|given.name|family.name|middle.name|'
    r'passenger.name|traveler.name|traveller.name|customer.name|account.name|'
    r'membership|frequent.flyer|loyalty|identity)\b|'
    r'여권|이메일|전자우편|전화|휴대폰|연락처|생년|생일|성명|국적|주소|우편번호|'
    r'승객.?이름|탑승자.?이름|신분증|회원번호|고객번호|마일리지', re.I)
_PERSONAL_AUTOCOMPLETE = {
    'name', 'honorific-prefix', 'given-name', 'additional-name', 'family-name', 'honorific-suffix',
    'nickname', 'username', 'email', 'tel', 'bday', 'bday-day', 'bday-month', 'bday-year',
    'sex', 'street-address', 'country', 'country-name', 'postal-code', 'organization',
    'organization-title', 'cc-name', 'cc-given-name', 'cc-additional-name', 'cc-family-name',
}


def _personal_field(target, metadata):
    # HTML autocomplete semantics override attractive labels such as "Search".
    autocomplete = str(target.get('autocomplete') or '').lower().split()
    if (str(target.get('type') or '').lower() in ('email', 'tel')
            or any(token in _PERSONAL_AUTOCOMPLETE or token.startswith(('tel-', 'address-'))
                   for token in autocomplete)):
        return True
    readable = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', metadata).replace('_', ' ').replace('-', ' ')
    if _PERSONAL.search(readable):
        return True
    generic_name = re.search(r'\bname\b|이름', readable, re.I)
    public_place = re.search(r'\b(airport|city|destination|origin)\b|공항|도시|출발지|도착지', readable, re.I)
    return bool(generic_name and not public_place)


def _decision(decision, reason, label='', summary=''):
    return {'decision': decision, 'reason': reason, 'label': label[:300], 'summary': summary[:1000]}


def _action(action, snapshot):
    if not isinstance(action, dict) or not isinstance(snapshot, dict):
        raise BrowserSafetyError('invalid_action')
    kind = action.get('type')
    if not isinstance(kind, str) or kind not in _ACTION_KEYS or set(action) - _ACTION_KEYS[kind]:
        raise BrowserSafetyError('unsupported_action')
    generation = action.get('snapshot_id')
    if (not isinstance(generation, str) or not 1 <= len(generation) <= 200
            or generation != snapshot.get('snapshot_id')):
        raise BrowserSafetyError('stale_snapshot')
    if kind in ('fill', 'select'):
        value = action.get('value')
        if not isinstance(value, str) or len(value) > 4000 or '\x00' in value:
            raise BrowserSafetyError('invalid_input')
    if kind == 'scroll':
        amount = action.get('amount', 500)
        if action.get('direction') not in ('up', 'down') or type(amount) is not int or not 1 <= amount <= 2000:
            raise BrowserSafetyError('invalid_scroll')
    if kind == 'wait':
        duration = action.get('seconds', 0.5)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 <= duration <= 2:
            raise BrowserSafetyError('invalid_wait')
    if kind not in ('click', 'fill', 'select'):
        return kind, {}
    identifier = action.get('id')
    controls = snapshot.get('controls')
    if not isinstance(identifier, str) or not isinstance(controls, list):
        raise BrowserSafetyError('unobserved_target')
    matches = [target for target in controls if isinstance(target, dict) and target.get('id') == identifier]
    if len(matches) != 1:
        raise BrowserSafetyError('unobserved_target')
    return kind, matches[0]


def _commit_url(url):
    parsed = urlsplit(url)
    path = unquote(unquote(parsed.path)).replace('_', ' ').replace('-', ' ')
    # Whole steps of the path: /checkout commits, /how-to-buy-a-laptop does not.
    steps = [re.sub(r'\.\w{1,5}$', '', step).strip() for step in path.split('/') if step.strip()]
    if any(_COMMIT_STEP.fullmatch(step) for step in steps) or steps[-1:] == ['post']:
        return True
    for key, value in parse_qsl(parsed.query):
        if key.lower() in ('action', 'operation', 'op', 'cmd', 'do', 'submit', 'confirm'):
            if _COMMIT.search(value) or key.lower() in ('submit', 'confirm'):
                return True
    return False


def classify_action(action, snapshot):
    """Classify observed DOM metadata, never a model's assertion of safety."""
    try:
        kind, target = _action(action, snapshot)
        if kind == 'navigate':
            destination = validate_public_url(action.get('url'))
            if _commit_url(destination):
                return _decision('manual', 'commit_navigation_requires_user', summary=destination)
            return _decision('allow', 'public_navigation', summary=destination)
        _url_parts(snapshot.get('url'))
    except BrowserSafetyError as error:
        return _decision('deny', error.code)
    if kind in ('scroll', 'back', 'wait'):
        return _decision('allow', 'ordinary_navigation')
    label = ' '.join(str(target.get(key) or '') for key in ('label', 'text', 'placeholder')).strip()
    metadata = label + ' ' + ' '.join(str(target.get(key) or '') for key in ('type', 'autocomplete', 'name'))
    page = str(snapshot.get('url', '')) + ' ' + str(snapshot.get('title', ''))
    input_type = str(target.get('type', '')).lower()
    role = str(target.get('role', '')).lower()
    sensitive_value = (kind in ('fill', 'select') and re.search(
        r'sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer\s+[A-Za-z0-9._-]{20,}',
        action.get('value', ''), re.I))
    if input_type == 'password' or _CREDENTIAL.search(metadata) or sensitive_value:
        return _decision('manual', 'credentials_require_user', label, '비밀번호·인증·결제 정보 입력은 사용자가 직접 진행합니다.')
    if kind in ('fill', 'select') and _LOGIN.search(page + ' ' + label):
        return _decision('manual', 'login_requires_user', label, '로그인 정보는 사용자가 직접 입력합니다.')
    if input_type == 'file':
        return _decision('manual', 'file_picker_requires_user', label, '파일 선택과 업로드는 사용자가 직접 진행합니다.')
    if target.get('download') or _DOWNLOAD.search(label):
        return _decision('manual', 'download_requires_user', label, '다운로드와 저장 위치 선택은 사용자가 직접 진행합니다.')
    if kind in ('fill', 'select'):
        if _personal_field(target, metadata):
            return _decision('confirm', 'information_disclosure', label,
                             '개인정보를 이 페이지에 입력합니다: ' + action.get('value', ''))
        if (input_type in ('search', 'date', 'time', 'datetime-local') or role == 'searchbox'
                or _SEARCH.search(metadata) or _FILTER.search(metadata)):
            return _decision('allow', 'search_or_filter_input', label)
        return _decision('confirm', 'information_disclosure', label,
                         '이 페이지에 다음 값을 입력합니다: ' + action.get('value', ''))
    # Check final-effect words before allowing a link: checkout/send links can
    # perform an action even when they are not HTML form submit buttons.
    href = target.get('href')
    names = [' '.join(str(target.get(key) or '').split()) for key in ('label', 'text')]
    leaves = isinstance(href, str) and bool(href.strip()) and not href.strip().startswith('#')
    if any(map(_COMMIT_LINK.fullmatch, names)) or not leaves and (
            _COMMIT.search(label) or role not in ('tab', 'option') and any(map(_COMMIT_LABEL.fullmatch, names))):
        return _decision('confirm', 'external_commit', label, '예약·결제·전송·게시 등 외부에 영향을 주는 작업일 수 있습니다.')
    if href:
        if not isinstance(href, str):
            return _decision('deny', 'invalid_target_url', label)
        try:
            destination = validate_public_url(urljoin(snapshot['url'], href))
        except BrowserSafetyError as error:
            return _decision('deny', error.code, label)
        if _commit_url(destination):
            return _decision('confirm', 'external_commit_url', label, destination)
        return _decision('allow', 'public_navigation', label, destination)
    if _SEARCH.search(label):
        return _decision('allow', 'search_submission', label)
    method = str(target.get('form_method') or '').lower()
    # HTMLButtonElement.type defaults to "submit" even without a form, so a
    # submit-type control only submits when it actually belongs to one.
    if (input_type in ('submit', 'image') and method) or method in ('post', 'put', 'patch', 'delete'):
        return _decision('confirm', 'form_submission', label, '이 양식의 내용을 웹사이트로 제출합니다.')
    # Non-submit controls may open filters, date pickers, menus, and other local UI.
    # Their labels are still checked for commit/download/credential operations.
    return _decision('allow', 'ordinary_control', label)


def _binding(url, snapshot_id, action):
    normalized, _, _, _ = _url_parts(url)
    if not isinstance(snapshot_id, str) or action.get('snapshot_id') != snapshot_id:
        raise BrowserSafetyError('stale_snapshot')
    encoded = json.dumps({'url': normalized, 'snapshot_id': snapshot_id, 'action': action},
                         ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


class ApprovalGate:
    """Only Python's reviewer can issue an approval; every token is single-use."""

    def __init__(self, reviewer=None, *, ttl_seconds=120, clock=time.monotonic):
        self.reviewer = reviewer
        self.ttl_seconds = max(1.0, min(300.0, float(ttl_seconds)))
        self.clock = clock
        self._tokens = {}
        self._lock = threading.Lock()

    def request(self, task, snapshot, action, cancelled=None):
        cancelled = cancelled or (lambda: False)
        if cancelled() or self.reviewer is None:
            return None
        snapshot, action = deepcopy(snapshot), deepcopy(action)
        policy = classify_action(action, snapshot)
        if policy['decision'] != 'confirm':
            return None
        token = secrets.token_urlsafe(32)
        try:
            binding = _binding(snapshot['url'], snapshot['snapshot_id'], action)
            context = str(snapshot.get('text', ''))
            if len(context) > 4500:
                context = context[:2200] + '\n…중간 내용 생략…\n' + context[-2200:]
            payload = {
                'task': str(task)[:1200], 'page_url': snapshot['url'],
                'page_title': str(snapshot.get('title', ''))[:300], 'action': action,
                'page_context': context,
                'target_label': policy['label'], 'summary': policy['summary'], 'token': token,
            }
            answer = self.reviewer(payload, cancelled=cancelled)
        except Exception:
            return None
        if (cancelled() or not isinstance(answer, dict) or answer.get('approved') is not True
                or not isinstance(answer.get('token'), str)
                or not secrets.compare_digest(answer['token'], token)):
            return None
        with self._lock:
            if len(self._tokens) >= 32:
                self._tokens.pop(next(iter(self._tokens)))
            self._tokens[token] = (binding, self.clock() + self.ttl_seconds)
        return token

    def consume(self, token, url, snapshot_id, action):
        if not isinstance(token, str):
            return False
        with self._lock:
            approved = self._tokens.pop(token, None)
        if approved is None or self.clock() >= approved[1]:
            return False
        try:
            binding = _binding(url, snapshot_id, action)
        except (BrowserSafetyError, ValueError, TypeError, AttributeError):
            return False
        return secrets.compare_digest(binding, approved[0])
