"""Local-only wake sensors. Audio stays in bounded memory and is never logged."""

from collections import deque
import math
from pathlib import Path
import queue
import re
import threading
import time
import unicodedata


_KOREAN_PARTICLES = (
    '에게서', '한테서', '으로부터', '에서부터', '으로', '에게', '한테', '께서',
    '에서', '부터', '까지', '보다', '처럼', '같이', '마저', '조차', '밖에',
    '이라고', '이라는', '이라며', '라고', '라는', '라며', '이랑', '하고',
    '은', '는', '이', '가', '을', '를', '도', '만', '의', '에', '께', '로', '와', '과', '랑',
)
_KOREAN_NAME_END = (r'(?=$|[^\w]|[야아]|(?:' + '|'.join(_KOREAN_PARTICLES)
                    + r')(?:은|는|도|만)?(?!\w))')


def is_wake_phrase(text, phrases):
    def clean(value):
        value = unicodedata.normalize('NFKC', value).casefold()
        return ' '.join(re.sub(r"[^\w\s]", " ", value).split())
    if not isinstance(text, str):
        return False
    candidate = clean(text)
    for phrase in phrases:
        if not isinstance(phrase, str):
            continue
        keyword = clean(phrase)
        if not keyword:
            continue
        # A Korean substring inside another word (빵이나, 아이나) is not the name.
        # Permit particles at a word boundary and vocatives followed by speech,
        # while excluding longer words such as 이나마/이나믹.
        left = r'(?<![a-z0-9_])' if keyword[0].isascii() and keyword[0].isalnum() else r'(?<!\w)'
        right = r'(?![a-z0-9_])' if keyword[-1].isascii() and keyword[-1].isalnum() else ''
        if '\uac00' <= keyword[-1] <= '\ud7a3' and keyword[-1] not in ('야', '아'):
            right = _KOREAN_NAME_END
        pattern = re.escape(keyword)
        # ASR may omit the space in an explicitly configured Korean greeting.
        # Keep the full phrase and its boundaries (never match 하헤이이나).
        if keyword == '헤이 이나':
            pattern = r'헤이\s*이나'
        if re.search(left + pattern + right, candidate):
            return True
    return False


_NAME_SOUNDS = (('L', 11), ('V', 20), ('L', 2), ('V', 0))     # ㅇㅣㄴㅏ
_ALIKE = (
    {('L', 17), ('L', 7), ('L', 8), ('L', 18)},      # ㅍ ㅂ ㅃ ㅎ
    {('L', 5), ('L', 2), ('L', 3)},                  # ㄹ ㄴ ㄷ
    {('V', 8), ('V', 13), ('V', 4), ('V', 12)},      # ㅗ ㅜ ㅓ ㅛ
    {('V', 0), ('V', 2), ('V', 9)},                  # ㅏ ㅑ ㅘ
    {('V', 20), ('V', 16), ('V', 19)},               # ㅣ ㅟ ㅢ
)
_LATIN_NAMES = frozenset(('ina', 'eena', 'inna', 'ena'))


def _sounds(word):
    result = []
    for char in word:
        code = ord(char) - 0xAC00
        result.append(('L', code // 588))
        result.append(('V', code % 588 // 28))
        if code % 28:
            result.append(('T', code % 28))
    return result


def _sound_distance(heard, name=_NAME_SOUNDS):
    def edit(sound):
        return .75 if sound[0] == 'T' else 1.0
    row = [0.0]
    for sound in name:
        row.append(row[-1] + edit(sound))
    for a in heard:
        new = [row[0] + edit(a)]
        for index, b in enumerate(name, 1):
            swap = 0.0 if a == b else .5 if any(a in group and b in group for group in _ALIKE) else 1.0
            new.append(min(row[index] + edit(a), new[-1] + edit(b), row[index - 1] + swap))
        row = new
    return row[-1]


def wake_name_distance(text):
    """How far the closest word in an unprompted transcript is from 이나.

    0 is the name itself, 0.5 one similar sound, 0.75 an extra final consonant;
    unrelated words score 1 or more. The name is two syllables and sits next to
    very common words, so wake_name_tolerance stays 0 (off) unless calls are
    being missed. Only a word start counts. None if no word.
    """
    if not isinstance(text, str):
        return None
    cleaned = unicodedata.normalize('NFKC', text).casefold()
    words = re.findall(r'[가-힣]+|[a-z]+', cleaned)
    best = None
    for index, word in enumerate(words):
        if word in _LATIN_NAMES:
            return 0.5 if word != 'ina' else 0.0
        if not '가' <= word[0] <= '힣':
            continue
        joined = word
        for following in words[index + 1:index + 3]:        # "파이 로", "파 이 로"
            if len(word) >= 3 or not '가' <= following[0] <= '힣':
                break
            joined += following
        for size in (2, 3, 4):
            if size <= len(joined):
                distance = _sound_distance(_sounds(joined[:size]))
                best = distance if best is None else min(best, distance)
    return best


def speaker_guarded_wake_candidate(result, phrases):
    """A strong name transcript may still carry Whisper's silence flag.

    This is only an ASR candidate, never authorization to wake. Callers must
    require an enabled, ready speaker filter and a real matched speaker result.
    Use a stricter word-confidence floor than the normal recognizer (-0.9).
    """
    probability = result.get('no_speech_probability')
    confidence = result.get('log_probability')
    return (result.get('reason') == 'low_confidence'
            and type(probability) in (int, float) and math.isfinite(probability)
            and 0 <= probability <= 1
            and type(confidence) in (int, float) and math.isfinite(confidence)
            and confidence >= -.4
            and is_wake_phrase(result.get('text'), phrases))


def independent_wake_candidate(result, phrases):
    """A weak name proposal may be checked by a separate local model.

    This is never a wake decision. The unprompted confirmation must still
    recognize the exact name with its normal confidence thresholds.
    """
    probability = result.get('no_speech_probability')
    confidence = result.get('log_probability')
    return (result.get('reason') == 'low_confidence'
            and type(probability) in (int, float) and math.isfinite(probability)
            and 0 <= probability <= .65
            and type(confidence) in (int, float) and math.isfinite(confidence)
            and confidence >= -1.5
            and is_wake_phrase(result.get('text'), phrases))


class Control:
    def __init__(self):
        self.stop = threading.Event()
        self.enabled = threading.Event()
        self.enabled.set()
        self.awake = threading.Event()
        self.audio_released = threading.Event()
        self.audio_released.set()
        self.requests = queue.Queue(maxsize=1)
        self._lock = threading.RLock()
        self.generation = 0
        self.status = "준비 중"
        self.sensors = {}
        self.metrics = {}
        self.last_activation = 0.0
        self._wake_cooldown_seconds = 0.0
        self._wake_not_before = 0.0
        self.output_level = 0.0
        self.level_at = 0.0
        self.input_level = 0.0
        self.input_level_at = 0.0
        self.input_history = deque(maxlen=30)
        self.output_history = deque(maxlen=30)
        self.visual_visible = True
        self.visual_demo_until = 0.0
        # Typed conversation (chat window). Messages live in memory only and
        # are never written to metrics, the status file or the log.
        self.chat_requested = False     # ask the UI thread to show the window
        self.chat_speak = False         # also read typed-chat answers aloud
        self.text_only = False          # typing only: microphone closed, no voice/clap/motion wake
        self._chat_active = False
        self._chat_inbox = queue.Queue(maxsize=8)
        self._chat_outbox = deque(maxlen=200)

    # ---- typed conversation --------------------------------------------
    def submit_chat(self, text):
        """Hand a typed message to the conversation. False if it cannot be taken now."""
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            return False
        text = text.strip()
        with self._lock:
            if self._chat_active:
                try:
                    self._chat_inbox.put_nowait(text)
                    return True
                except queue.Full:
                    return False
            while True:
                try:
                    self._chat_inbox.get_nowait()
                except queue.Empty:
                    break
            return self.request_wake(("chat", text))

    def begin_chat(self):
        with self._lock:
            self._chat_active = True

    def next_chat(self, timeout):
        try:
            return self._chat_inbox.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return None

    def end_chat(self, only_if_idle=False):
        """Close the typed session; returns messages that arrived too late.

        With ``only_if_idle`` nothing is closed while a message is waiting
        (returns None), so an idle timeout cannot swallow a message.
        """
        with self._lock:
            if only_if_idle and not self._chat_inbox.empty():
                return None
            self._chat_active = False
            late = []
            while True:
                try:
                    late.append(self._chat_inbox.get_nowait())
                except queue.Empty:
                    return late

    def chat_post(self, role, text):
        """Show a line in the chat window: role is 'ina' or 'note'."""
        if isinstance(text, str) and text.strip():
            with self._lock:
                self._chat_outbox.append((role, text.strip()))

    def chat_take(self):
        with self._lock:
            lines = list(self._chat_outbox)
            self._chat_outbox.clear()
            return lines

    def report(self, source, status):
        with self._lock:
            self.sensors[source] = status

    def sensor_snapshot(self):
        with self._lock:
            return dict(self.sensors)

    def metric(self, key, value):
        with self._lock:
            self.metrics[key] = value

    def metric_snapshot(self):
        with self._lock:
            return dict(self.metrics)

    def configure_wake(self, cooldown_seconds=2.0):
        seconds = float(cooldown_seconds)
        if not math.isfinite(seconds) or not 0 <= seconds <= 30:
            raise ValueError("Wake cooldown must be between 0 and 30 seconds")
        with self._lock:
            self._wake_cooldown_seconds = seconds

    def wake_cooldown_remaining(self):
        with self._lock:
            return max(0.0, self._wake_not_before - time.monotonic())

    def set_output_level(self, value):
        with self._lock:
            self.output_level = max(0.0, min(1.0, float(value)))
            self.level_at = time.monotonic()
            self._append_level(self.output_history, self.level_at, self.output_level)

    @staticmethod
    def _append_level(history, now, value):
        if history and now - history[-1][0] < 0.05:
            timestamp, previous = history[-1]
            history[-1] = (timestamp, max(previous, value))
        else:
            history.append((now, value))

    def set_input_level(self, value, rms=None):
        with self._lock:
            self.input_level = max(0.0, min(1.0, float(value)))
            self.input_level_at = time.monotonic()
            self._append_level(self.input_history, self.input_level_at, self.input_level)
            if rms is not None:
                self.metrics['microphone_rms'] = round(float(rms), 4)

    def visual_snapshot(self):
        with self._lock:
            now = time.monotonic()
            states = {"듣는 중": "listening", "생각 중": "thinking", "말하는 중": "speaking"}
            state = states.get(self.status, "idle")
            if not self.enabled.is_set():
                state = "paused"
            elif self.awake.is_set() and state == "idle":
                state = "listening"
            output = self.output_level if now - self.level_at < 0.3 else 0.0
            incoming = self.input_level if now - self.input_level_at < 0.3 else 0.0
            if state == 'paused':
                output = incoming = 0.0
            level = incoming if state == 'listening' else output if state == 'speaking' else 0.0
            def recent(history):
                if state == 'paused':
                    return []
                return [value if now - timestamp < 1.5 else 0.0 for timestamp, value in history]
            return {"state": state, "level": level, "activation": self.last_activation,
                    "input_level": incoming, "output_level": output,
                    "input_history": recent(self.input_history),
                    "output_history": recent(self.output_history),
                    "visible": self.visual_visible, "demo_until": self.visual_demo_until}

    def request_wake(self, source, generation=None):
        with self._lock:
            if self.stop.is_set() or not self.enabled.is_set() or self.awake.is_set():
                return False
            if generation is not None and generation != self.generation:
                return False
            if not self.requests.empty():
                return False
            now = time.monotonic()
            if source in ("voice", "clap", "motion") and self.text_only:
                return False
            if source in ("voice", "clap", "motion") and now < self._wake_not_before:
                self.metrics["wake_cooldown_rejections"] = self.metrics.get("wake_cooldown_rejections", 0) + 1
                return False
            self.generation += 1
            self.awake.set()
            self.last_activation = now
            # Never store a typed message or arbitrary source string in metrics.
            safe_source = ("text" if isinstance(source, tuple) else source if source in
                           ("voice", "clap", "motion", "manual", "tray", "keyboard") else "other")
            self.metrics["last_wake_source"] = safe_source
            self.metrics["wake_count"] = self.metrics.get("wake_count", 0) + 1
            self.requests.put_nowait((self.generation, source))
            return True

    def standby(self, expected_generation=None):
        with self._lock:
            if expected_generation is not None and expected_generation != self.generation:
                return
            self.generation += 1
            self.awake.clear()
            self._wake_not_before = time.monotonic() + self._wake_cooldown_seconds
            self.output_level = 0.0
            self.input_level = 0.0
            self.input_history.clear()
            self.output_history.clear()
            self.status = "대기 중" if self.enabled.is_set() else "감지 일시 정지"

    def pause(self):
        with self._lock:
            self.enabled.clear()
            self.generation += 1
            self.awake.clear()
            self.output_level = 0.0
            self.input_level = 0.0
            self.input_history.clear()
            self.output_history.clear()
            while True:
                try:
                    self.requests.get_nowait()
                except queue.Empty:
                    break
            self.status = "감지 일시 정지"

    def resume(self):
        with self._lock:
            if self.enabled.is_set():
                # Already running: bumping the generation here would cancel an
                # active conversation whose teardown standby() is then ignored,
                # leaving awake set and every later wake request refused.
                return
            self.generation += 1
            self.enabled.set()
            self.status = "대기 중"

    def shutdown(self):
        self.stop.set()
        self.enabled.clear()
        self.generation += 1

    def cancelled(self):
        return self.stop.is_set() or not self.enabled.is_set()


class DoubleClap:
    def __init__(self, threshold=0.04):
        self.threshold = threshold
        self.noise = 0.005
        self.frame = 0
        self.start = None
        self.last = 0
        self.first = None

    def feed(self, rms):
        self.frame += 1
        if rms >= max(self.threshold, self.noise * 5):
            if self.start is None:
                self.start = self.frame
            self.last = self.frame
            return False
        if self.start is None:
            self.noise = self.noise * 0.98 + rms * 0.02
            return False
        if self.frame - self.last < 3:
            return False
        duration, onset = self.last - self.start + 1, self.start
        self.start = None
        if duration > 7:
            self.first = None
            return False
        if self.first is not None:
            gap = onset - self.first
            if 10 <= gap <= 45:
                self.first = None
                return True
            if gap < 10:
                return False
        self.first = onset
        return False


class LocalWake:
    def __init__(self, settings, control, root):
        self.settings = settings
        self.control = control
        self.root = Path(root)
        from voice.local_speech import get_local_recognizer
        self.recognizer = get_local_recognizer(settings, self.root)
        control.configure_wake(settings.get("wake_cooldown_seconds", 2.0))
        self.clips = queue.Queue(maxsize=1)
        self.voice_ready = threading.Event()
        self.decoded_clips = 0
        self.noise_clips = 0
        self.confirmation_checks = 0
        self.confirmation_rejections = 0
        self.submitted_clips = 0
        self.recent_wake_checks = deque(maxlen=8)
        self.threads = []

    def start(self):
        voice_only = (self.settings.get("wake_voice", True)
                      and not self.settings.get("wake_clap", True)
                      and not self.settings.get("wake_motion", True))
        disabled = "사용 안 함: 음성 호출만 사용" if voice_only else "사용 안 함"
        if not self.settings.get("wake_clap", True):
            self.control.report("clap", disabled)
        if not self.settings.get("wake_motion", True):
            self.control.report("motion", disabled)
        if self.settings.get("wake_voice", True):
            self._start(self._recognize, "ina-local-voice")
        else:
            self.control.report("voice", "사용 안 함")
        if self.settings.get("wake_voice", True) or self.settings.get("wake_clap", True):
            self._start(self._audio, "ina-local-audio")
        if self.settings.get("wake_motion", True):
            from wake.motion_wake import MotionWakeWorker
            worker = MotionWakeWorker(
                self.settings, self.root / "models" / "pose_landmarker_lite.task",
                self.control.stop, self.control.enabled, self.control.awake,
                self.control.request_wake, self.control.report,
            )
            self._start(worker.run, "ina-local-motion")

    def _start(self, target, name):
        thread = threading.Thread(target=target, name=name, daemon=True)
        self.threads.append(thread)
        thread.start()

    def close(self):
        self.control.shutdown()
        for thread in self.threads:
            thread.join(timeout=2)

    def _report_voice_ready(self, speaker_status):
        self.control.metric('speaker_enrollment_needed', bool(speaker_status.get('enabled') and not speaker_status.get('ready')))
        if not speaker_status.get("enabled"):
            self.control.report("speaker", "사용 안 함")
            self.control.report("voice", "로컬 호출어 준비 완료")
        elif speaker_status.get("ready"):
            self.control.report("speaker", "등록된 목소리 확인 준비 완료")
            self.control.report("voice", "로컬 호출어 준비 완료: 등록된 목소리만 허용")
        else:
            reason = speaker_status.get("reason")
            if reason in ("profile_missing", "profile_invalid"):
                message = "화자 등록 필요: python -s -m setup.enroll_voice enroll 실행"
            elif reason == "backend_missing":
                message = "화자 인식 패키지 필요: sherpa-onnx 설치"
            elif reason in ("model_missing", "model_mismatch", "model_invalid"):
                message = "화자 인식 모델 준비 또는 확인 필요"
            else:
                message = "화자 확인 준비 안 됨: 등록 상태 확인 필요"
            self.control.report("speaker", message)
            self.control.report("voice", message)

    def _report_face_ready(self, status):
        if not status.get('enabled'):
            self.control.report('face', '사용 안 함')
        elif status.get('ready'):
            self.control.report('face', '목소리 확인 실패 시 얼굴로 확인' if status.get('fallback')
                                else '호출 시 등록된 얼굴 확인')
        elif status.get('reason') in ('profile_missing', 'profile_invalid'):
            self.control.report('face', '얼굴 등록 필요: python -s -m setup.enroll_face enroll 실행')
        elif status.get('reason') == 'backend_missing':
            self.control.report('face', '얼굴 인식 패키지 필요: opencv 설치')
        else:
            self.control.report('face', '얼굴 모델 준비 필요: python -s -m setup.setup_face 실행')

    def _feedback(self, state):
        self.control.metric('wake_gate_status', state)
        self.control.metric('wake_feedback_until', time.monotonic() + 8)

    def _remember_wake_check(self, reason):
        # Fixed states and scalar diagnostics only; no words, audio or vectors.
        metrics = self.control.metric_snapshot()
        keys = ('last_wake_check_at', 'last_wake_clip_seconds', 'last_wake_asr_form',
                'last_wake_voiced_seconds', 'last_wake_speaker_reference', 'last_wake_voice_style',
                'last_wake_speech_score', 'last_wake_short_score',
                'last_no_speech_probability', 'last_log_probability',
                'last_wake_confirmation_result', 'last_wake_confirmation_name_detected',
                'last_wake_confirmation_name_distance',
                'last_wake_confirmation_model', 'last_wake_confirmation_seconds',
                'last_wake_confirmation_no_speech_probability', 'last_wake_confirmation_log_probability')
        self.recent_wake_checks.append(dict({key: metrics.get(key) for key in keys}, reason=reason))
        self.control.metric('recent_wake_checks', list(self.recent_wake_checks))

    def _recognize(self):
        control = self.control
        try:
            if not self.recognizer.prepare(cancelled=control.stop.is_set):
                return
            confirmation_recognizer = self.recognizer
            confirmation_model = self.settings.get('wake_confirmation_model', 'base')
            if confirmation_model != 'base':
                from voice.local_speech import get_wake_confirmation_recognizer
                confirmation_recognizer = get_wake_confirmation_recognizer(self.settings, self.root)
                if not confirmation_recognizer.prepare(cancelled=control.stop.is_set):
                    return
            separate_confirmation = confirmation_recognizer is not self.recognizer
            control.metric('wake_confirmation_model', confirmation_model)
            from wake.speaker_identity import get_speaker_verifier
            verifier = get_speaker_verifier(self.settings, self.root)
            self._report_voice_ready(verifier.status())
            from wake.face_identity import get_face_verifier, needs_setup as face_needs_setup
            from voice.speech_gate import contains_speech
            contains_speech(bytes(3200), 16000, self.settings)   # load the detector now
            face = get_face_verifier(self.settings, self.root)
            self._report_face_ready({**face.status(), 'fallback': face.fallback
                                     and verifier.status().get('ready') is True})
            self.voice_ready.set()
            profile_checked_at = time.monotonic()
        except Exception as error:
            if getattr(error, "reason", None) == "model_missing":
                control.report("voice", "호출 모델 없음: setup.setup_models와 setup.setup_wake_confirmation을 확인해 주세요.")
            else:
                control.report("voice", f"초기화 실패: {type(error).__name__}")
            return
        while not control.stop.is_set():
            try:
                generation, clip = self.clips.get(timeout=0.2)
            except queue.Empty:
                if time.monotonic()-profile_checked_at >= 1:
                    self._report_voice_ready(verifier.status())
                    profile_checked_at = time.monotonic()
                continue
            if control.cancelled() or control.awake.is_set() or generation != control.generation:
                continue
            cancelled = lambda expected=generation: (control.cancelled() or control.awake.is_set()
                                                     or expected != control.generation)
            face_check = None
            try:
                # A previous speaker score must not describe the next clip.
                control.metric('last_wake_check_at', round(time.time(), 3))
                control.metric('last_wake_clip_seconds', round(len(clip) / 32000, 3))
                control.metric('last_wake_speaker_result', None)
                control.metric('last_wake_speaker_score', None)
                control.metric('last_wake_face_result', None)
                control.metric('last_wake_face_score', None)
                control.metric('last_wake_name_detected', False)
                control.metric('last_wake_confirmation_result', 'not_attempted')
                control.metric('last_wake_confirmation_model', None)
                control.metric('last_wake_confirmation_seconds', None)
                control.metric('last_wake_confirmation_name_detected', False)
                control.metric('last_wake_confirmation_name_distance', None)
                control.metric('last_wake_confirmation_no_speech_probability', None)
                control.metric('last_wake_confirmation_log_probability', None)
                for name in ('last_wake_speaker_reference', 'last_wake_speech_score',
                             'last_wake_short_score', 'last_wake_voiced_seconds', 'last_wake_asr_form', 'last_wake_voice_style'):
                    control.metric(name, None)
                control.metric('last_no_speech_probability', None)
                control.metric('last_log_probability', None)
                # A cough, a key press or a chair is not a call. Drop it here,
                # quietly, before the name-biased recognizer can read a name
                # into it.
                spoken, speech_seconds = contains_speech(clip, 16000, self.settings)
                control.metric('last_wake_speech_seconds', speech_seconds)
                if not spoken:
                    self.noise_clips += 1
                    control.metric('ignored_noise_clips', self.noise_clips)
                    control.metric('last_voice_result', 'not_speech')
                    continue
                self._feedback('transcribing')
                result = self.recognizer.transcribe(
                    clip, sample_rate=16000, cancelled=cancelled,
                    hotwords=self.settings.get("wake_hotwords", "이나, 이나야"),
                    language="ko",
                )
                self.decoded_clips += 1
                control.metric("decoded_clips", self.decoded_clips)
                if result["no_speech_probability"] is not None:
                    control.metric("last_no_speech_probability", round(result["no_speech_probability"], 3))
                    control.metric("last_log_probability", round(result["log_probability"], 3))
                if cancelled():
                    continue
                matched = is_wake_phrase(result["text"], self.settings["wake_phrases"])
                control.metric('last_wake_name_detected', matched)
                form = ''.join(char for char in unicodedata.normalize('NFKC', result['text']).casefold()
                               if char.isalnum())
                control.metric('last_wake_asr_form', 'name_only' if form == '이나' else
                               'name_variant' if form in ('이나야', 'ina', '헤이이나', 'heyIna'.casefold()) else
                               'sentence' if matched else 'other')
                speaker_guarded = False
                if not result['accepted'] and speaker_guarded_wake_candidate(result, self.settings['wake_phrases']):
                    speaker_status = verifier.status()
                    speaker_guarded = (speaker_status.get('enabled') is True
                                       and speaker_status.get('ready') is True)
                independently_checked = (separate_confirmation and independent_wake_candidate(
                    result, self.settings['wake_phrases']))
                if not result["accepted"] and not speaker_guarded and not independently_checked:
                    control.metric("last_voice_result", result["reason"])
                    self._feedback('speech_unclear' if matched else 'idle')
                    if matched:
                        self._remember_wake_check(result['reason'])
                    continue
                control.metric("last_voice_result", 'matched_after_speech_check' if speaker_guarded
                               else "matched" if matched else "different_phrase")
                if matched:
                    # Hotwords help find a candidate but may bias unrelated
                    # speech toward the name. Confirm the SAME in-memory clip
                    # without that hint before any speaker check or activation.
                    # This only runs for candidates, using an installed CPU model.
                    # Search multiple decoding paths for the short proper name;
                    # only the final top transcript may authorize activation.
                    self._feedback('confirming')
                    # With face_mode=fallback a matching voice is enough, and the
                    # camera stays off unless the voice check fails. Without a
                    # working voice filter the face is always required.
                    voice_filter = verifier.status()
                    face_fallback = (face.enabled and face.fallback and voice_filter.get('enabled') is True
                                     and voice_filter.get('ready') is True)
                    if face.enabled and not face_fallback:
                        # The camera needs about a second to open. Look for the
                        # enrolled face while the name is being confirmed; the
                        # check is abandoned if this clip is not a wake after all.
                        face_check = face.start_check(cancelled)
                    # wake_name_confirmation=false trusts a confident first reading: any
                    # sentence the recognizer hears the name in wakes, at the cost of more
                    # false wakes from speech that merely sounds like the name. A weak
                    # first reading is still confirmed below.
                    trust_first = (self.settings.get('wake_name_confirmation', True) is False
                                   and result['accepted'] and not independently_checked)
                    if trust_first:
                        confirmation, confirmation_used = result, 'none'
                        control.metric('last_wake_confirmation_result', 'skipped')
                    else:
                        self.confirmation_checks += 1
                        # wake_name_tolerance > 0 also accepts an unprompted
                        # reading that only sounds like the name (하이로, 파일로).
                        try:
                            tolerance = min(1.0, max(0.0, float(self.settings.get('wake_name_tolerance', 0))))
                        except (TypeError, ValueError):
                            tolerance = 0.0

                        def named(text):
                            if is_wake_phrase(text, self.settings['wake_phrases']):
                                return True
                            distance = wake_name_distance(text) if tolerance else None
                            return distance is not None and distance <= tolerance
                        control.metric('wake_confirmation_checks', self.confirmation_checks)
                        confirmation_started = time.monotonic()
                        confirmation_used = 'base'
                        confirmation = self.recognizer.transcribe(
                            clip, sample_rate=16000, cancelled=cancelled, hotwords=None, language='ko',
                            beam_size=5,
                        )
                        if cancelled():
                            control.metric('last_wake_confirmation_result', 'cancelled')
                            continue
                        confirmed_name = named(confirmation['text'])
                        base_confirmed = confirmation['accepted'] and confirmed_name
                        # Preserve the small/fast model's successful name readings.
                        # A weaker first-pass proposal must be confirmed by the
                        # independent model even if base's second reading agrees.
                        can_confirm = confirmation.get('reason') in ('recognized', 'low_confidence', 'empty')
                        if separate_confirmation and can_confirm and (not base_confirmed or independently_checked):
                            confirmation_used = 'small'
                            confirmation = confirmation_recognizer.transcribe(
                                clip, sample_rate=16000, cancelled=cancelled, hotwords=None,
                                language='ko', beam_size=5,
                            )
                            if cancelled():
                                control.metric('last_wake_confirmation_result', 'cancelled')
                                continue
                            confirmed_name = named(confirmation['text'])
                        control.metric('last_wake_confirmation_model', confirmation_used)
                        control.metric('last_wake_confirmation_seconds', round(time.monotonic() - confirmation_started, 3))
                        control.metric('last_wake_confirmation_name_detected', confirmed_name)
                        control.metric('last_wake_confirmation_name_distance', wake_name_distance(confirmation['text']))
                        for source, target in (
                                ('no_speech_probability', 'last_wake_confirmation_no_speech_probability'),
                                ('log_probability', 'last_wake_confirmation_log_probability')):
                            value = confirmation.get(source)
                            if type(value) in (int, float) and math.isfinite(value):
                                control.metric(target, round(value, 3))
                        # A speaker match must never override failed unbiased ASR.
                        confirmation_result = ('low_confidence' if confirmation.get('reason') == 'low_confidence'
                                               else 'rejected') if not confirmation['accepted'] else (
                                               'matched' if confirmed_name else 'name_absent')
                        if independently_checked and confirmation_used != 'small':
                            confirmation_result = 'rejected'
                        control.metric('last_wake_confirmation_result', confirmation_result)
                        if confirmation_result != 'matched':
                            self.confirmation_rejections += 1
                            control.metric('wake_confirmation_rejections', self.confirmation_rejections)
                            control.metric('last_voice_result', 'confirmation_' + confirmation_result)
                            self._remember_wake_check('confirmation_' + confirmation_result)
                            self._feedback('idle')
                            continue
                    self._feedback('checking')
                    speaker = verifier.verify(clip, sample_rate=16000, cancelled=cancelled,
                                              wake_phrase=confirmation['text'])
                    control.metric("last_speaker_result", speaker["reason"])
                    control.metric('last_wake_speaker_result', speaker['reason'])
                    control.metric('last_wake_speaker_score', speaker.get('score'))
                    control.metric('last_wake_speaker_reference', speaker.get('reference'))
                    control.metric('last_wake_speech_score', speaker.get('speech_score'))
                    control.metric('last_wake_short_score', speaker.get('wake_score'))
                    control.metric('last_wake_voiced_seconds', speaker.get('voiced_seconds'))
                    control.metric('last_wake_voice_style', speaker.get('matched_style'))
                    self._remember_wake_check(speaker['reason'])
                    score = speaker.get("score")
                    if isinstance(score, (int, float)) and math.isfinite(score):
                        control.metric("last_speaker_score", round(score, 3))
                    verified = speaker['accepted'] and (not speaker_guarded or speaker['reason'] == 'matched')
                    via_face = False
                    if (not verified and face_fallback and not speaker_guarded and not cancelled()
                            and speaker['reason'] in ('different_speaker', 'speech_too_short')):
                        # The name was confirmed but the voice was not (short,
                        # hoarse, noisy). The enrolled face may vouch instead.
                        face_check = face.start_check(cancelled)
                        via_face = True
                    face_blocked = None
                    if (verified or via_face) and face_check is not None and not cancelled():
                        self._feedback('face_checking')
                        seen = face_check.result(timeout=float(self.settings.get('face_check_seconds', 3.0)) + 5)
                        control.metric('last_wake_face_result', seen['reason'])
                        control.metric('last_wake_face_score', seen.get('score'))
                        if not seen['accepted']:
                            face_blocked = seen['reason']
                        elif via_face:
                            verified = True
                    if face_blocked is not None:
                        # A confirmed name in the right voice is still not a
                        # wake unless the enrolled face is in front of the camera.
                        if not cancelled():
                            self._remember_wake_check('face_' + face_blocked)
                            if face_needs_setup(face_blocked):
                                self._report_face_ready({'enabled': True, 'ready': False, 'reason': face_blocked})
                                self._feedback('face_setup_needed')
                            else:
                                self._feedback('face_camera_error' if face_blocked in (
                                    'camera_unavailable', 'timeout', 'error') else
                                    'face_not_seen' if face_blocked == 'no_face' else 'face_rejected')
                    elif verified and not cancelled():
                        self._feedback('accepted')
                        self._report_voice_ready({"enabled": speaker["reason"] != "disabled", "ready": True})
                        if control.request_wake("voice", generation=generation):
                            control.metric('last_voice_wake_at', round(time.time(), 3))
                            control.metric('last_voice_wake_score', speaker.get('score'))
                            control.metric('last_voice_wake_identity', 'face' if via_face else
                                           'voice_and_face' if face_check is not None else 'voice')
                            # Freeze the successful gate evidence; later idle
                            # clips may replace last-check diagnostics only.
                            control.metric('last_voice_wake_gate', 'first_reading_trusted' if confirmation_used == 'none'
                                           else 'small_name_confirmed' if confirmation_used == 'small'
                                           else 'unbiased_name_confirmed')
                            control.metric('last_voice_wake_confirmation_result', 'matched')
                            control.metric('last_voice_wake_confirmation_name_detected', True)
                            for source, target in (
                                    ('no_speech_probability', 'last_voice_wake_confirmation_no_speech_probability'),
                                    ('log_probability', 'last_voice_wake_confirmation_log_probability')):
                                value = confirmation.get(source)
                                control.metric(target, round(value, 3) if type(value) in (int, float)
                                               and math.isfinite(value) else None)
                    elif speaker["reason"] in ("profile_missing", "profile_invalid", "model_missing",
                                                "model_mismatch", "model_invalid", "backend_missing"):
                        self._report_voice_ready({"enabled": True, "ready": False, "reason": speaker["reason"]})
                        self._feedback('setup_needed')
                    elif not cancelled():
                        self._feedback('speech_too_short' if speaker['reason'] == 'speech_too_short'
                                       else 'speaker_rejected')
                else:
                    self._feedback('idle')
            except Exception as error:
                self._feedback('error')
                control.report("voice", f"인식 오류: {type(error).__name__}")
            finally:
                if face_check is not None:
                    face_check.cancel()

    def _submit(self, frames, generation):
        if not self.voice_ready.is_set():
            return
        audio = b"".join(frames)
        try:
            self.clips.put_nowait((generation, audio))
            self.submitted_clips += 1
            self.control.metric("submitted_clips", self.submitted_clips)
        except queue.Full:
            pass  # Keep microphone collection responsive; never build a backlog.

    def _audio(self):
        import numpy as np
        import sounddevice as sd
        from voice.speech_gate import frame_detector
        control = self.control
        while not control.stop.is_set():
            if control.text_only and not control.cancelled() and not control.awake.is_set():
                # Text-only mode: the microphone stays closed, not merely ignored.
                control.report("audio", "음성 호출 끔: 마이크를 사용하지 않습니다")
                control.stop.wait(0.2)
                continue
            if control.cancelled() or control.awake.is_set() or control.wake_cooldown_remaining() > 0:
                control.stop.wait(0.1)
                continue
            generation = control.generation
            detector = DoubleClap(self.settings.get("clap_rms", 0.04))
            robust = self.settings.get("voice_detector", "webrtc") == "silero"
            vad = frame_detector(self.settings)
            pre_roll = deque(maxlen=10)
            frames = []
            voiced_run = silence = speech_count = 0
            try:
                control.audio_released.clear()
                # A wake request may have arrived just before opening the stream.
                if control.cancelled() or control.awake.is_set() or generation != control.generation:
                    continue
                with sd.RawInputStream(device=self.settings.get("microphone_device", 1),
                                       samplerate=16000, channels=1, dtype="int16",
                                       blocksize=320) as stream:
                    control.report("audio", "로컬 마이크 감지 중")
                    while (not control.cancelled() and not control.awake.is_set()
                           and not control.text_only and generation == control.generation):
                        data, overflowed = stream.read(320)
                        if (generation != control.generation or control.cancelled() or control.awake.is_set()
                                or control.text_only):
                            break
                        if overflowed:
                            detector = DoubleClap(self.settings.get("clap_rms", 0.04))
                            frames.clear()
                            pre_roll.clear()
                            voiced_run = silence = speech_count = 0
                            continue
                        frame = bytes(data)
                        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
                        rms = float(np.sqrt(np.mean(samples * samples)))
                        if not robust:
                            control.set_input_level(min(1.0, rms / 0.05), rms)
                        if self.settings.get("wake_clap", True) and detector.feed(rms):
                            control.request_wake("clap", generation=generation)
                            break
                        if not self.voice_ready.is_set():
                            if robust:
                                control.set_input_level(0.0, rms)
                            continue
                        speech = vad.is_speech(frame, 16000)
                        if robust:
                            # Show a level only while someone is speaking, not for room noise.
                            control.set_input_level(min(1.0, rms / 0.05) if speech else 0.0, rms)
                        if not frames:
                            pre_roll.append(frame)
                            voiced_run = voiced_run + 1 if speech else 0
                            if voiced_run >= 3:
                                frames.extend(pre_roll)
                                speech_count = voiced_run
                            continue
                        frames.append(frame)
                        speech_count += int(speech)
                        silence = 0 if speech else silence + 1
                        if silence >= 25 or len(frames) >= 150:
                            if speech_count >= 10:
                                self._submit(frames, generation)
                            frames = []
                            pre_roll.clear()
                            voiced_run = silence = speech_count = 0
            except Exception as error:
                control.report("audio", f"마이크 오류: {type(error).__name__}; 재시도 중")
                control.stop.wait(3)
            finally:
                control.audio_released.set()
