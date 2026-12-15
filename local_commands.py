"""Exact local conversation controls; never interpret arbitrary app commands."""

from difflib import SequenceMatcher
import re
import unicodedata


def _normalize_command(text):
    # Keep every script instead of deleting foreign words around a command.
    # Normalize again after casefold so composed/decomposed accents match.
    value = unicodedata.normalize('NFKC', unicodedata.normalize('NFKC', text).casefold())
    return ''.join(char for char in value
                   if char.isalnum() or unicodedata.category(char).startswith('M'))


_STANDBY_COMMANDS = frozenset(_normalize_command(text) for text in (
    '종료', '종료해', '종료해줘', '종료해주세요', '종료해요',
    '대화종료', '대화종료해', '대화종료해줘', '대화끝', '대화그만',
    '프로그램종료', '프로그램종료해', '프로그램종료해줘',
    '그만', '그만해', '그만해줘', '그만하자', '그만할게',
    '대기', '대기해', '대기해줘', '대기모드', '대기모드로',
    '쉬어', '쉬어도돼', '꺼져', '중지', '중지해', '중지해줘',
    'stop', 'end', 'exit', 'quit', 'goodbye',
    'go to sleep', 'end conversation', 'stop listening',
    '終了', '終了して', '会話終了', 'さようなら',
    '结束', '結束', '结束对话', '結束對話', '再见', '再見',
    'adiós', 'termina la conversación',
    'au revoir', 'arrête la conversation',
    'Gespräch beenden', 'Auf Wiedersehen',
))
_NAME_PREFIXES = tuple(_normalize_command(name) for name in (
    '헤이 이나', '이나야', '이나', 'hey ina', 'ina',
))


def _command_value(text):
    if not isinstance(text, str):
        return None
    value = _normalize_command(text)
    for name in _NAME_PREFIXES:
        if value.startswith(name):
            value = value[len(name):]
            break
    if value.startswith('이제'):
        value = value[2:]
    return value


def is_standby_command(text):
    return _command_value(text) in _STANDBY_COMMANDS


_END_WORDS = tuple(_normalize_command(word) for word in (
    '종료', '그만', '대기', '쉬어', '쉬고', '쉬자', '꺼져', '끝내', '끝낼', '여기까지',
    '잘자', '잘가', '안녕히', '수고했', '조용', '닥쳐',
    'stop', 'bye', 'sleep', 'exit', 'quit', 'standby', 'shut up', "that's all", 'that is all',
))
# Talk about ending, a refusal to end, or ending something other than Ina.
_NOT_END_WORDS = tuple(_normalize_command(word) for word in (
    '하지마', '지마', '지말', '말고', '않', '라는', '라고', '란', '설명', '어떻게', '뭐', '무슨', '왜',
    '얼마', '시간', '의미', '뜻', '단어',
    '유튜브', '음악', '노래', '영상', '탭', '브라우저', '크롬', '메모장', '앱', '창을', '창닫', '작업',
    '타이머', '알람', '컴퓨터', 'pc', '피씨', '피시', '볼륨', '소리', '파일', '다운로드', '검색',
    "don't", 'do not', 'not', 'never', 'mean', 'what', 'how', 'why',
    'youtube', 'music', 'song', 'video', 'tab', 'browser', 'chrome', 'app', 'window', 'timer', 'alarm',
))


# An utterance made of nothing but ending words, polite endings and fillers.
_END_ONLY = re.compile(
    '^(?:(?:이제|오늘은|오늘|지금은|지금|그럼|그래|일단|나는|나|너는|넌|너|우리|자|좀|됐어|됐고|고마워요?|고맙습니다|감사합니다|대화|프로그램|들어가서?|가서|이만|푹)*'
    '(?:종료(?!됐|되)|그만|대기|쉬어|쉬고|쉬자|쉬세요|꺼져|끝내|끝낼|여기까지|잘자|잘가|안녕히|수고했|수고하셨|조용|닥쳐)'
    '(?:상태로|모드로|해도돼|합니다|할게|할래|하자|하고|해|히|줘|주세요|주무세요|계세요|가세요|들어가|가있어|있어|가|말해|좀'
    '|습니다|어요|어|요|자|게|래|도돼|이제|오늘은|고마워요?|고맙습니다|감사합니다|은|는)*)+$')
_END_ONLY_ENGLISH = re.compile(
    '^(?:ok|okay|thanks|thankyou|please|now|fornow|alright|well|so|good)*'
    '(?:stop|goodbye|byebye|bye|sleep|gotosleep|exit|quit|standby|shutup|thatsall|thatisall|goodnight)'
    '(?:ok|okay|thanks|thankyou|please|now|fornow|stop|goodbye|byebye|bye|goodnight|thatsall|thatisall)*$')


def is_end_request(text):
    """Whether the whole utterance only asks to end the conversation.

    The dialogue loop then ends at once, silently and without the model, so
    nothing else may be in the sentence: "조용한 카페 찾아줘" or "수고했어, 내일
    날씨 알려줘" are requests. Other wordings are left to the model, which ends
    the conversation itself when may_end_conversation agrees.
    """
    if is_standby_command(text):
        return True
    value = _command_value(text)
    return bool(value and len(value) <= 30 and (_END_ONLY.match(value) or _END_ONLY_ENGLISH.match(value)))


def may_end_conversation(text):
    """Whether the model may end the conversation for this utterance.

    Looser than is_end_request, because the model has already judged the
    meaning: a short utterance that names ending and neither negates it, asks
    about it, nor aims it at an app or media.
    """
    if is_end_request(text):
        return True
    value = _command_value(text)
    if not value or len(value) > 30:
        return False
    return (any(word in value for word in _END_WORDS)
            and not any(word in value for word in _NOT_END_WORDS))


_PC = '(?:지금|당장|바로)*(?:pc|피씨|피시|컴퓨터|컴)(?:를|을|은|는|도|좀|이제|지금|당장|바로|전원|자체|그냥|완전히)*'
# Only these endings are an order. Anything else ("종료 시간", "꺼도 돼", "종료했어",
# "종료 안 할래") talks about it, and a wrong guess here turns the PC off.
_PC_OFF = re.compile('^(?:' + _PC + '(?:종료(?:해|하자|할게|할래|시켜|부탁해)?|꺼|끄자|끌게|끌래)'
                     '(?:라|줘|줘요|주세요|줄래|줄래요|요)?'
                     '|(?:shutdown|turnoff|poweroff)(?:the|my|this)?(?:pc|computer)(?:please|now)?)$')
_PC_OFF_CANCEL = re.compile('^(?:' + _PC + '(?:종료|셧다운|(?:끄|꺼지)(?:는거|는것|기))(?:를|을|는|은)?'
                            '(?:취소|하지마|하지말|안할래|안해|멈춰|중지|그만)[가-힣]{0,5}'
                            '|' + _PC + '(?:끄|꺼지)지(?:마|말)[가-힣]{0,5}'
                            '|(?:종료|셧다운)(?:를|을)?취소[가-힣]{0,5}'
                            '|cancel(?:the)?(?:pc|computer)?shutdown)$')


def pc_power_command(text):
    """'shutdown', 'cancel' or None for an explicit whole-PC power request.

    Only a short sentence that names the PC and turning it off; a screen, an
    app or a question about it is not one.
    """
    value = _command_value(text)
    if not value or len(value) > 24:
        return None
    if _PC_OFF_CANCEL.match(value):
        return 'cancel'
    if _PC_OFF.match(value):
        return 'shutdown'
    return None


def is_own_echo(heard, spoken):
    """Whether a heard utterance is mostly the assistant's own recent words.

    Only for a clip captured while the assistant was speaking. A request to end
    is never treated as echo, so the user can always stop it.
    """
    if not isinstance(heard, str) or not isinstance(spoken, str) or is_end_request(heard):
        return False
    heard, spoken = _normalize_command(heard), _normalize_command(spoken[-600:])
    if len(heard) < 6 or not spoken:
        return False
    blocks = SequenceMatcher(None, heard, spoken, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks if block.size >= 2) >= .65 * len(heard)


_BROWSER_COMMANDS = {}
for _action, _target, _phrases in (
    ('pause_media', 'current', (
        '음악 멈춰', '음악 멈춰줘', '음악 꺼줘', '음악 중지', '음악 중지해', '음악 중지해줘',
        '음악 꺼', '음악 좀 꺼줘', '음악 꺼주세요', '음악 정지', '음악 정지해', '음악 정지해줘', '음악 그만',
        '노래 꺼', '노래 좀 꺼줘', '노래 꺼주세요', '노래 정지', '노래 정지해', '노래 정지해줘', '노래 그만',
        '음악 종료', '음악 종료해', '음악 종료해줘', '음악 일시정지', '음악 일시정지해',
        '노래 멈춰', '노래 멈춰줘', '노래 꺼줘', '노래 중지', '노래 중지해', '노래 중지해줘',
        '노래 종료', '노래 종료해', '노래 종료해줘', '노래 일시정지', '노래 일시정지해',
        'stop music', 'stop the music', 'pause music', 'pause the music',
        'stop the song', 'pause the song', 'turn off the music',
    )),
    ('pause_media', 'youtube', (
        '유튜브 멈춰', '유튜브 멈춰줘', '유튜브 중지', '유튜브 중지해', '유튜브 중지해줘',
        '유튜브 정지', '유튜브 정지해', '유튜브 정지해줘',
        '유튜브 일시정지', '유튜브 일시정지해', '유튜브 음악 멈춰', '유튜브 음악 꺼줘',
        '유튜브 노래 멈춰', '유튜브 노래 꺼줘',
        'stop YouTube', 'YouTube stop', 'pause YouTube', 'pause YouTube music',
    )),
    ('resume_media', 'current', (
        '음악 다시 재생해', '음악 다시 재생해줘', '음악 다시 틀어줘', '음악 계속 재생해',
        '음악 재개', '음악 재개해', '노래 다시 재생해', '노래 다시 재생해줘', '노래 다시 틀어줘',
        '노래 계속 재생해', '노래 재개', '노래 재개해',
        'resume music', 'resume the music', 'resume the song', 'continue playing music',
        'play the music again', 'play the song again',
    )),
    ('resume_media', 'youtube', (
        '유튜브 다시 재생해', '유튜브 다시 재생해줘', '유튜브 다시 틀어줘', '유튜브 계속 재생해',
        '유튜브 재개', '유튜브 재개해', '유튜브 음악 다시 재생해', '유튜브 노래 다시 틀어줘',
        'resume YouTube', 'resume YouTube music', 'continue playing YouTube',
    )),
    ('close_tab', 'youtube', (
        '유튜브 종료', '유튜브 종료해', '유튜브 종료해줘', '유튜브 종료해주세요',
        '유튜브 닫아', '유튜브 닫아줘', '유튜브 닫아주세요', '유튜브 꺼줘',
        '유튜브 꺼', '유튜브 꺼주세요', '유튜브 탭 닫아', '유튜브 탭 닫아줘',
        'close YouTube', 'close the YouTube tab', 'close YouTube tab', 'exit YouTube',
    )),
    ('close_tab', 'current', (
        '이 탭 닫아', '이 탭 닫아줘', '현재 탭 닫아', '현재 탭 닫아줘', '탭 닫아', '탭 닫아줘',
        'close this tab', 'close current tab', 'close the current tab',
    )),
):
    for _phrase in _phrases:
        _BROWSER_COMMANDS[_normalize_command(_phrase)] = (_action, _target)


def browser_command(text):
    """Return an exact explicit media/tab request, never a fuzzy task or code.

    'current' is the Ina-owned browser's current tab; execution belongs to the
    browser tool. Bare conversation-end commands are deliberately separate.
    """
    command = _BROWSER_COMMANDS.get(_command_value(text))
    if command is None:
        return None
    action, target = command
    return {'action': action, 'target': target}
