import socket
import unittest
from unittest.mock import Mock, patch

from agents.web.browser_safety import ApprovalGate, BrowserSafetyError, classify_action, validate_public_url


def public_dns(*args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', 443))]


def snapshot(**target):
    return {'snapshot_id': 'observed-1', 'url': 'https://example.com/page', 'title': 'Test page',
            'controls': [{'id': 'opaque-1', 'role': 'button', 'tag': 'button', 'type': 'button',
                          'label': '', 'text': '', 'href': '', **target}]}


def action(kind='click', **values):
    result = {'type': kind, 'snapshot_id': 'observed-1', **values}
    if kind in ('click', 'fill', 'select'):
        result.setdefault('id', 'opaque-1')
    return result


class PublicURLTests(unittest.TestCase):
    def test_normalizes_public_http_urls_without_losing_path_query_or_fragment(self):
        self.assertEqual(validate_public_url('HTTPS://EXAMPLE.COM.:443/a?q=hello#section', resolver=public_dns),
                         'https://example.com/a?q=hello#section')
        self.assertEqual(validate_public_url('http://8.8.8.8:8080/a'), 'http://8.8.8.8:8080/a')
        self.assertEqual(validate_public_url('https://[2606:4700:4700::1111]/'),
                         'https://[2606:4700:4700::1111]/')

    def test_rejects_non_web_credentials_local_hosts_and_non_public_addresses(self):
        urls = ['file:///C:/secret', 'javascript:alert(1)', 'data:text/html,x',
                'https://user:password@example.com/', 'https://user@example.com/',
                'http://localhost/', 'http://printer/', 'http://machine.local/',
                'http://service.internal/', 'http://127.0.0.1/', 'http://10.1.2.3/',
                'http://169.254.169.254/', 'http://100.64.0.1/', 'http://0.0.0.0/',
                'http://[::1]/', 'http://[::ffff:127.0.0.1]/', 'https://example.com\\@localhost/',
                'https://example.com\n/', 'https://example.com:0/', 'https://example.com:65536/']
        for url in urls:
            with self.subTest(url=url), self.assertRaises(BrowserSafetyError):
                validate_public_url(url, resolver=public_dns)

    def test_private_or_mixed_dns_answers_are_denied(self):
        for addresses in (['127.0.0.1'], ['93.184.216.34', '192.168.1.1'], ['::1']):
            resolver = lambda *args, **kwargs: [(0, 0, 0, '', (address, 443)) for address in addresses]
            with self.subTest(addresses=addresses), self.assertRaises(BrowserSafetyError) as caught:
                validate_public_url('https://example.com/', resolver=resolver)
            self.assertEqual(caught.exception.code, 'non_public_url')

    def test_redirect_and_second_dns_resolution_are_checked_independently(self):
        resolver = Mock(side_effect=[public_dns(), [(0, 0, 0, '', ('10.0.0.1', 443))]])
        self.assertTrue(validate_public_url('https://example.com/', resolver=resolver))
        with self.assertRaises(BrowserSafetyError):
            validate_public_url('https://example.com/redirected', resolver=resolver)
        with self.assertRaises(BrowserSafetyError):
            validate_public_url('http://127.0.0.1/redirected', resolver=public_dns)

    def test_dns_failure_does_not_guess_public(self):
        for resolver in (Mock(return_value=[]), Mock(side_effect=socket.gaierror('private details'))):
            with self.assertRaises(BrowserSafetyError) as caught:
                validate_public_url('https://example.com/', resolver=resolver)
            self.assertEqual(str(caught.exception), 'url_dns_unavailable')

    def test_long_public_resource_url_requires_explicit_bounded_length(self):
        url = 'https://example.com/bundle.js?modules=' + 'a' * 9000
        with self.assertRaises(BrowserSafetyError):
            validate_public_url(url, resolver=public_dns)
        self.assertEqual(validate_public_url(url, resolver=public_dns, max_length=65536), url)
        # Relaxed resource validation never changes the navigation policy default.
        with patch('agents.web.browser_safety.socket.getaddrinfo', side_effect=public_dns):
            self.assertEqual(classify_action(action('navigate', url=url), snapshot())['decision'], 'deny')
        with self.assertRaises(BrowserSafetyError):
            validate_public_url('https://example.com/' + 'a' * 65536, resolver=public_dns, max_length=65536)
        for limit in (0, -1, 65537, True, 65536.0, None):
            with self.subTest(limit=limit), self.assertRaises(BrowserSafetyError):
                validate_public_url('https://example.com/', resolver=public_dns, max_length=limit)

    def test_relaxed_resource_length_keeps_all_destination_checks(self):
        suffix = 'a' * 8000
        urls = ['http://127.0.0.1/' + suffix, 'https://user:secret@example.com/' + suffix,
                'https://example.com/\n' + suffix, 'https://example.com\\@localhost/' + suffix,
                'file:///C:/' + suffix]
        for url in urls:
            with self.subTest(prefix=url[:50]), self.assertRaises(BrowserSafetyError):
                validate_public_url(url, resolver=public_dns, max_length=65536)
        private_dns = lambda *args, **kwargs: [(0, 0, 0, '', ('10.0.0.1', 443))]
        with self.assertRaises(BrowserSafetyError) as caught:
            validate_public_url('https://example.com/' + suffix, resolver=private_dns, max_length=65536)
        self.assertEqual(caught.exception.code, 'non_public_url')


class ActionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('agents.web.browser_safety.socket.getaddrinfo', side_effect=public_dns))

    def test_observed_search_navigation_and_filters_do_not_require_approval(self):
        cases = [(action(), snapshot(label='검색', type='submit', form_method='post')),
                 (action('fill', value='내일 날씨'), snapshot(role='searchbox', type='search')),
                 (action('fill', value='2026-12-01'), snapshot(type='date', label='출발일')),
                 (action('select', value='price'), snapshot(label='정렬')),
                 (action(), snapshot(role='link', href='/news', label='뉴스')),
                 (action(), snapshot(role='tab', label='상세 정보')),
                 (action('scroll', direction='down', amount=500), snapshot()),
                 (action('back'), snapshot()), (action('wait', seconds=0.5), snapshot())]
        for act, snap in cases:
            with self.subTest(action=act, label=snap['controls'][0]['label']):
                self.assertEqual(classify_action(act, snap)['decision'], 'allow')

    def test_final_commits_and_unknown_form_submits_require_native_approval(self):
        for label in ('결제하기', '예약 확정', '메시지 보내기', '게시하기', 'Pay now', 'Delete', 'Submit'):
            with self.subTest(label=label):
                self.assertEqual(classify_action(action(), snapshot(label=label))['decision'], 'confirm')
        self.assertEqual(classify_action(action(), snapshot(label='Continue', type='submit', form_method='post'))['decision'], 'confirm')
        self.assertEqual(classify_action(action('fill', value='name@example.com'),
                                         snapshot(label='이메일 주소'))['decision'], 'confirm')

    def test_buttons_named_only_after_the_act_need_approval(self):
        for label in ('예약', '예약 취소', '신청', '등록', '회원 탈퇴', '가입하기', 'Place your order', 'Complete booking', 'Book',
                      'Check out', 'Proceed to payment', 'Cancel booking', 'Unsubscribe', 'Reply', 'Tweet', 'Agree'):
            for fields in ({'label': label}, {'label': label, 'text': label}, {'label': label, 'role': 'link', 'href': '#'}):
                with self.subTest(fields=fields):
                    self.assertEqual(classify_action(action(), snapshot(**fields))['decision'], 'confirm')
        for fields in ({'label': '예약', 'role': 'tab'}, {'label': '예약 안내'}, {'label': 'Book reviews'}, {'label': '등록일순'}):
            with self.subTest(fields=fields):
                self.assertEqual(classify_action(action(), snapshot(**fields))['decision'], 'allow')

    def test_reading_links_are_not_mistaken_for_commits(self):
        for label, href in (('구독자 100만 채널', '/channel/1'), ('게시판', '/board'), ('일정 확정 소식', '/news/3'),
                            ('삼성페이 결제 방법', '/help/7'), ('노트북 고르는 법', '/how-to-buy-a-laptop'),
                            ('새 글', '/blog/post/123'), ('How to delete cookies', '/cookies')):
            with self.subTest(label=label):
                self.assertEqual(classify_action(action(), snapshot(role='link', label=label, href=href))['decision'], 'allow')
                self.assertEqual(classify_action(action('navigate', url='https://example.com' + href), snapshot())['decision'], 'allow')
        for label, href in (('결제하기', '/next'), ('Buy now', '/item/1'), ('Delete', '/item/1'), ('계속', '/order/confirm'),
                            ('계속', '/delete-account'), ('계속', '/cart/buy-now.php'), ('구독', '/channel/1')):
            with self.subTest(label=label, href=href):
                self.assertEqual(classify_action(action(), snapshot(role='link', label=label, href=href))['decision'], 'confirm')

    def test_public_flight_search_fields_are_allowed_without_personal_data_review(self):
        for label in ('Airport', 'Origin', 'From', 'To', 'Cabin', 'Passenger count',
                      'Adults', 'Children', '공항', '출발지', '도착지', '좌석 등급',
                      '도시 또는 공항 이름', 'Airport name'):
            with self.subTest(label=label):
                policy = classify_action(action('fill', value='test'), snapshot(type='text', label=label))
                self.assertEqual(policy['decision'], 'allow')
                self.assertEqual(policy['reason'], 'search_or_filter_input')

    def test_personal_fields_override_date_search_and_flight_metadata(self):
        fields = [
            {'type': 'date', 'label': 'Passport expiry date'},
            {'type': 'date', 'name': 'passportExpiryDate'},
            {'type': 'date', 'label': '생년월일'},
            {'role': 'searchbox', 'label': 'Search name'},
            {'type': 'search', 'label': 'Name search'},
            {'type': 'search', 'label': '승객 이름 검색'},
            {'type': 'search', 'label': 'Airport passenger name'},
            {'label': 'Search', 'autocomplete': 'section-passenger given-name'},
            {'label': 'Airport', 'autocomplete': 'name'},
            {'label': 'Date', 'autocomplete': 'bday'},
            {'label': 'From', 'autocomplete': 'street-address'},
            {'label': 'To', 'autocomplete': 'shipping address-line1'},
            {'label': 'Search', 'type': 'email'},
            {'label': 'Search', 'type': 'tel'},
            {'label': 'Search', 'name': 'passengerFirstName'},
        ]
        for metadata in fields:
            with self.subTest(metadata=metadata):
                policy = classify_action(action('fill', value='test'), snapshot(**metadata))
                self.assertEqual(policy['decision'], 'confirm')
                self.assertEqual(policy['reason'], 'information_disclosure')

    def test_credentials_and_downloads_require_manual_user_handoff(self):
        for metadata in ({'type': 'password'}, {'label': '인증번호'}, {'autocomplete': 'cc-number'},
                         {'label': 'API key'}, {'type': 'file'}, {'label': 'Download'}, {'download': True}):
            with self.subTest(metadata=metadata):
                self.assertEqual(classify_action(action('fill', value='test'), snapshot(**metadata))['decision'], 'manual')
        snap = snapshot(label='이메일')
        snap['url'] = 'https://example.com/login'
        self.assertEqual(classify_action(action('fill', value='test'), snap)['decision'], 'manual')
        self.assertEqual(classify_action(action('fill', value='sk-' + 'x' * 30),
                                         snapshot(role='searchbox', type='search'))['decision'], 'manual')

    def test_model_approval_flags_stale_ids_and_unobserved_targets_are_denied(self):
        invalid = [action(approved=True), action(allow_commit=True), action(approval_token='forged'),
                   action(snapshot_id='old'), action(id='unknown'), action('wait', seconds=True),
                   action('wait', seconds=3), action('scroll', direction='down', amount=9999),
                   action('fill', value='a' * 4001)]
        for act in invalid:
            with self.subTest(action=act):
                self.assertEqual(classify_action(act, snapshot())['decision'], 'deny')

    def test_navigate_from_blank_is_allowed_but_direct_commit_urls_need_handoff(self):
        snap = snapshot()
        snap['url'] = 'about:blank'
        self.assertEqual(classify_action(action('navigate', url='https://example.com/search?q=buy+book'), snap)['decision'], 'allow')
        for url in ('https://example.com/checkout', 'https://example.com/order?confirm=true',
                    'https://example.com/action?op=delete', 'https://example.com/%73ubmit'):
            with self.subTest(url=url):
                self.assertEqual(classify_action(action('navigate', url=url), snap)['decision'], 'manual')

    def test_click_commit_destination_needs_token_even_with_harmless_label(self):
        self.assertEqual(classify_action(action(), snapshot(label='Continue', href='/checkout'))['decision'], 'confirm')
        self.assertEqual(classify_action(action(), snapshot(label='News', href='http://localhost/'))['decision'], 'deny')


class ApprovalGateTests(unittest.TestCase):
    def setUp(self):
        self.snap = snapshot(label='예약 확정')
        self.act = action()
        self.now = 100.0
        self.reviewer = Mock(side_effect=lambda payload, **kwargs: {'approved': True, 'token': payload['token']})
        self.gate = ApprovalGate(self.reviewer, clock=lambda: self.now)

    def test_approval_consumes_exactly_one_action(self):
        token = self.gate.request('예약해 줘', self.snap, self.act)
        self.assertIsInstance(token, str)
        self.assertTrue(self.gate.consume(token, self.snap['url'], self.snap['snapshot_id'], self.act))
        self.assertFalse(self.gate.consume(token, self.snap['url'], self.snap['snapshot_id'], self.act))
        payload = self.reviewer.call_args.args[0]
        self.assertEqual(payload['page_url'], self.snap['url'])
        self.assertEqual(payload['action'], self.act)
        self.assertIn('예약 확정', payload['target_label'])

    def test_review_context_is_bounded_and_keeps_page_start_and_final_total(self):
        self.snap['text'] = '서울 → 부산\n' + 'x' * 10000 + '\n총 59,800원'
        self.gate.request('예약', self.snap, self.act)
        context = self.reviewer.call_args.args[0]['page_context']
        self.assertLessEqual(len(context), 4500)
        self.assertIn('서울 → 부산', context)
        self.assertIn('총 59,800원', context)

    def test_token_cannot_replay_against_different_page_snapshot_or_action(self):
        changes = [('https://other.example.com/', 'observed-1', self.act),
                   (self.snap['url'], 'observed-2', self.act),
                   (self.snap['url'], 'observed-1', action(id='other'))]
        for url, generation, act in changes:
            token = self.gate.request('예약', self.snap, self.act)
            self.assertFalse(self.gate.consume(token, url, generation, act))
            self.assertFalse(self.gate.consume(token, self.snap['url'], self.snap['snapshot_id'], self.act))

    def test_exact_input_value_is_bound_to_approval(self):
        snap = snapshot(label='이메일')
        approved = action('fill', value='one@example.com')
        token = self.gate.request('이메일 입력', snap, approved)
        self.assertFalse(self.gate.consume(token, snap['url'], snap['snapshot_id'], action('fill', value='two@example.com')))

    def test_missing_denied_malformed_and_forged_review_default_to_denial(self):
        self.assertIsNone(ApprovalGate().request('예약', self.snap, self.act))
        for answer in (None, True, {'approved': True}, {'approved': 'true', 'token': 'forged'},
                       {'approved': True, 'token': 'forged'}, {'approved': False}):
            with self.subTest(answer=answer):
                self.gate.reviewer = Mock(return_value=answer)
                self.assertIsNone(self.gate.request('예약', self.snap, self.act))
        self.gate.reviewer = Mock(side_effect=RuntimeError('review failed'))
        self.assertIsNone(self.gate.request('예약', self.snap, self.act))

    def test_manual_and_ordinary_actions_cannot_obtain_commit_tokens(self):
        for snap in (snapshot(label='Download'), snapshot(role='tab', label='Details')):
            self.assertIsNone(self.gate.request('작업', snap, self.act))
        self.reviewer.assert_not_called()

    def test_timeout_and_cancellation_invalidate_approval(self):
        token = self.gate.request('예약', self.snap, self.act)
        self.now = 220.0
        self.assertFalse(self.gate.consume(token, self.snap['url'], self.snap['snapshot_id'], self.act))
        self.reviewer.reset_mock()
        self.assertIsNone(self.gate.request('예약', self.snap, self.act, cancelled=lambda: True))
        self.reviewer.assert_not_called()
        cancelled = [False]
        def review(payload, **kwargs):
            cancelled[0] = True
            return {'approved': True, 'token': payload['token']}
        self.gate.reviewer = review
        self.assertIsNone(self.gate.request('예약', self.snap, self.act, cancelled=lambda: cancelled[0]))


if __name__ == '__main__':
    unittest.main()
