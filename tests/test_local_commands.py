import unittest
import unicodedata

from conversation.local_commands import (browser_command, is_end_request, is_own_echo, is_standby_command,
                            may_end_conversation, pc_power_command)


class StandbyCommandsTests(unittest.TestCase):
    def test_explicit_conversation_end_is_local(self):
        for text in ('종료해', '이나, 이제 종료해 줘.', '그만하자', '대기 모드로',
                     '프로그램 종료해', 'INA, stop!', '쉬어'):
            with self.subTest(text=text):
                self.assertTrue(is_standby_command(text))

    def test_model_may_end_for_a_loosely_worded_end_request(self):
        for text in ('종료해', '이제 종료하자', '이나, 종료할게.', '오늘은 여기까지 하자', '이제 됐어 그만 쉬어',
                     '대기 상태로 가 있어', '이제 그만 말해', '수고했어 들어가', '조용히 해', "OK that's all, bye"):
            with self.subTest(text=text):
                self.assertTrue(is_end_request(text))
                self.assertTrue(may_end_conversation(text))

    def test_requests_that_contain_an_ending_word_are_not_swallowed(self):
        for text in ('서울 대기질 알려줘', '대기업 채용 공고 찾아줘', '조용한 카페 찾아줘', '끝내주는 맛집 추천해줘',
                     '쉬고 싶은데 여행지 추천해줘', '전시회 종료일 알려줘', '행사 언제 종료돼?', '잘 자는 법 알려줘',
                     '수고했어 내일 날씨 알려줘', '여기까지 읽고 요약해줘', '카톡 종료해줘', '엑셀 종료해줘',
                     '조용필 노래 틀어줘', '경기는 2대 1로 종료되었습니다', 'bus stop near me', 'sleep tips'):
            with self.subTest(text=text):
                self.assertFalse(is_end_request(text))
        # Odd wordings still end, but only when the model itself asks for it.
        self.assertFalse(is_end_request('나 이제 자러 갈게 그만 들어'))
        self.assertTrue(may_end_conversation('나 이제 자러 갈게 그만 들어'))

    def test_model_may_not_end_for_talk_about_ending_or_other_targets(self):
        for text in ('종료라는 명령을 설명해 줘', '종료하지 말고 계속 도와줘', '종료라는 단어', '종료하지 마',
                     '유튜브 종료해 줘', '노래 그만 틀어', '메모장 종료해', '대기 시간이 얼마야',
                     '종료하면 어떻게 돼?', '오늘 날씨 알려줘', "don't stop", '', None, 0,
                     '종료 ' + '그리고 ' * 12 + '계속'):
            with self.subTest(text=text):
                self.assertFalse(is_end_request(text))
                self.assertFalse(may_end_conversation(text))

    def test_app_actions_and_discussion_about_ending_do_not_end_conversation(self):
        for text in ('메모장 종료해', '브라우저 종료해 줘', '종료해라고 하면 어떻게 돼?',
                     '대기 시간이 얼마야', '종료하지 마', '', None, 0):
            with self.subTest(text=text):
                self.assertFalse(is_standby_command(text))

    def test_bare_end_still_means_ina_standby_after_a_music_request(self):
        requests = (
            ('유튜브에서 노래 틀어줘', False),
            ('종료', True),
            ('유튜브 종료해', False),
            ('이나, 이제 종료해 줘.', True),
            ('노래 종료', False),
            ('음악 꺼줘', False),
            ('종료!', True),
        )
        for text, expected in requests:
            with self.subTest(text=text):
                self.assertIs(is_standby_command(text), expected)

    def test_explicit_media_or_app_target_never_becomes_ina_standby(self):
        for text in ('유튜브 종료', '유튜브 종료해 줘', '유튜브 꺼줘', '유튜브 그만',
                     '노래 종료', '노래 중지해', '음악 꺼줘', '음악 중지',
                     '유튜브 프로그램 종료', '브라우저 닫아줘', '메모장 꺼줘',
                     'stop YouTube', 'YouTube stop', 'close YouTube', 'pause the music',
                     'stop the song', '유튜브 종료하고 대기해'):
            for prefix in ('', '이나, ', '이나, 이제 ', 'Hey Ina, '):
                with self.subTest(text=prefix+text):
                    self.assertFalse(is_standby_command(prefix+text))

    def test_browser_commands_distinguish_media_pause_resume_and_tab_close(self):
        for text, action, target in (
            ('음악 멈춰', 'pause_media', 'current'),
            ('노래 꺼줘', 'pause_media', 'current'),
            ('음악 꺼', 'pause_media', 'current'),
            ('음악 좀 꺼줘', 'pause_media', 'current'),
            ('유튜브 꺼', 'close_tab', 'youtube'),
            ('탭 닫아', 'close_tab', 'current'),
            ('노래 종료', 'pause_media', 'current'),
            ('음악 중지해 줘', 'pause_media', 'current'),
            ('유튜브 일시정지해', 'pause_media', 'youtube'),
            ('유튜브 음악 꺼줘', 'pause_media', 'youtube'),
            ('음악 다시 재생해', 'resume_media', 'current'),
            ('노래 다시 틀어줘', 'resume_media', 'current'),
            ('유튜브 다시 재생해', 'resume_media', 'youtube'),
            ('유튜브 종료해', 'close_tab', 'youtube'),
            ('유튜브 닫아줘', 'close_tab', 'youtube'),
            ('현재 탭 닫아줘', 'close_tab', 'current'),
            ('Pause the music', 'pause_media', 'current'),
            ('Stop YouTube', 'pause_media', 'youtube'),
            ('Resume the song', 'resume_media', 'current'),
            ('Resume YouTube', 'resume_media', 'youtube'),
            ('Close YouTube', 'close_tab', 'youtube'),
            ('Close this tab', 'close_tab', 'current'),
        ):
            for prefix in ('', '이나, 이제 ', 'Hey INA, '):
                with self.subTest(text=prefix+text):
                    self.assertEqual(browser_command(prefix+text+'!'), {'action': action, 'target': target})
                    self.assertFalse(is_standby_command(prefix+text))

    def test_bare_conversation_end_never_becomes_a_browser_command(self):
        for text in ('종료', '종료해', '이나, 이제 종료해 줘', '그만', '대화 끝',
                     'stop', 'end conversation', '프로그램 종료해'):
            with self.subTest(text=text):
                self.assertTrue(is_standby_command(text))
                self.assertIsNone(browser_command(text))

    def test_browser_classifier_requires_whole_explicit_command_and_returns_fresh_data(self):
        for text in ('음악 멈추는 법 알려줘', '유튜브 닫아줘라고 하면 돼?', '음악 멈추지 마',
                     '노래 꺼줘 다음에 다시 틀어줘', '유튜브 종료하고 대기해',
                     '음악 틀어줘', '노래 틀어줘', '유튜브에서 음악 찾아줘',
                     'tell me how to pause music', 'do not close YouTube',
                     'close YouTube and open Chrome', 'pause music браузер',
                     '브라우저 종료해', '메모장 종료해', '', None, 42):
            with self.subTest(text=text):
                self.assertIsNone(browser_command(text))
        first = browser_command('ＩＮＡ， ＰＡＵＳＥ ＴＨＥ ＭＵＳＩＣ！')
        self.assertEqual(first, {'action': 'pause_media', 'target': 'current'})
        first['target'] = 'changed'
        self.assertEqual(browser_command('pause the music'), {'action': 'pause_media', 'target': 'current'})

    def test_exact_multilingual_end_phrases_are_local(self):
        for text in ('go to sleep', 'end conversation', 'stop listening',
                     '終了', '終了して', '会話終了', 'さようなら',
                     '结束', '結束', '结束对话', '結束對話', '再见', '再見',
                     'adiós', 'termina la conversación', 'au revoir', 'arrête la conversation',
                     'Gespräch beenden', 'Auf Wiedersehen'):
            with self.subTest(text=text):
                self.assertTrue(is_standby_command(text))
                self.assertTrue(is_standby_command('INA, '+text+'!'))

    def test_unicode_width_case_and_combining_accents_are_consistent(self):
        for text in ('ＩＮＡ， ＳＴＯＰ！', 'ＡＵＦ ＷＩＥＤＥＲＳＥＨＥＮ',
                     'ADIÓS', 'ARRÊTE LA CONVERSATION', 'Gespräch beenden', '이나, 이제 종료해'):
            with self.subTest(text=text):
                self.assertTrue(is_standby_command(text))
                self.assertTrue(is_standby_command(unicodedata.normalize('NFD', text)))

    def test_foreign_app_names_and_additional_words_are_not_deleted_into_a_stop(self):
        for text in ('Chromeを終了して', 'ブラウザーを終了', '结束浏览器', '結束瀏覽器',
                     'stop música', 'stop musique', 'stop браузер', 'stop संगीत', 'stop موسيقى',
                     'end conversation in the document', 'stop listening to music',
                     'do not go to sleep', 'adiós meaning', 'au revoir traduction',
                     'Gespräch beenden erklären', 'goodbye 再见', '이나 메모장 종료해',
                     'inatechnics stop', 'my ina stop', 'パイロ、終了して', '派罗，结束'):
            with self.subTest(text=text):
                self.assertFalse(is_standby_command(text))


class OwnEchoTests(unittest.TestCase):
    SPOKEN = '유튜브에서 요청하신 음악을 재생했습니다. 내일 서울은 대체로 맑고 최고 기온은 15도입니다.'

    def test_misheard_copy_of_own_sentence_is_echo(self):
        for heard in ('내일 서울은 대체로 맑고 최고 기온은', '서울은 대채로 맑고 최고 기온은 15도입니다',
                      '요청하신 음악을 재생했습니다'):
            with self.subTest(heard=heard):
                self.assertTrue(is_own_echo(heard, self.SPOKEN))

    def test_user_requests_are_not_echo(self):
        for heard in ('음악 꺼 줘', '그만', '이제 종료해', '모레 부산 날씨는 어때', '유튜브 음악 소리 좀 줄여 줘', ''):
            with self.subTest(heard=heard):
                self.assertFalse(is_own_echo(heard, self.SPOKEN))
        self.assertFalse(is_own_echo('내일 서울은 대체로 맑고', ''))
        self.assertFalse(is_own_echo('내일 서울은 대체로 맑고', None))


class PcPowerTests(unittest.TestCase):
    def test_explicit_pc_shutdown(self):
        for text in ('PC 종료해', 'PC종료해', '이나, PC 종료해 줘', '피씨 꺼 줘', '컴퓨터 종료해 주세요',
                     '컴퓨터 전원 꺼', '이제 컴퓨터 꺼줘', 'pc를 종료해', '지금 컴퓨터 꺼줘', '컴퓨터 지금 꺼줘', 'PC 종료', 'shut down the PC', 'turn off my computer'):
            with self.subTest(text=text):
                self.assertEqual(pc_power_command(text), 'shutdown')
                self.assertFalse(is_end_request(text))

    def test_cancel(self):
        for text in ('PC 종료 취소', 'PC 종료 취소해 줘', '컴퓨터 종료 하지 마', 'PC 종료 멈춰', 'PC 종료 안 할래', '컴퓨터 끄지 마',
                     'PC 꺼지는 거 취소해줘', '종료 취소해줘', 'cancel shutdown'):
            with self.subTest(text=text):
                self.assertEqual(pc_power_command(text), 'cancel')

    def test_talking_about_shutdown_never_turns_the_pc_off(self):
        for text in ('컴퓨터 종료 시간 알려줘', '컴퓨터 종료 예약해줘', '컴퓨터 종료 방법 알려줘', '컴퓨터 끄는 법 알려줘',
                     '컴퓨터 꺼도 돼?', 'PC 종료했어?', '컴퓨터 종료가 안 돼', '컴퓨터 꺼질 것 같아', '컴퓨터 종료할까?',
                     '컴퓨터 왜 꺼져', 'PC 종료되면 알려줘', '컴퓨터 꺼졌어'):
            with self.subTest(text=text):
                self.assertIsNone(pc_power_command(text))

    def test_everything_else_is_not_a_power_request(self):
        for text in ('종료해', '이나 종료', '컴퓨터 화면 꺼 줘', 'PC 소리 꺼', '컴퓨터 꺼져 있어', 'PC 종료하면 어떻게 돼',
                     '유튜브 종료해', '컴퓨터에서 메모장 종료해', 'PC 종료하는 방법 알려 줘', '', None):
            with self.subTest(text=text):
                self.assertIsNone(pc_power_command(text))
