"""One Claude conversation per wake session: text in, streamed speech out.

Claude has no speech-to-speech endpoint, so a turn is: the caller's transcript
-> a streamed Messages API reply -> each finished sentence synthesized on this
PC and played at once. Tools run between rounds. Importing this module opens
neither a device nor a network connection, and no audio is written to disk.

The conversation history is append-only. Assistant turns are replayed exactly
as the API returned them (thinking blocks included); an answer the user talked
over is never rewritten, only described in a note on the next user turn.
"""

from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import queue
import re
import sys
import threading
import time

from core.claude_client import claude_tools, request_options, tool_uses
from voice.speech_synth import SAMPLE_RATE, speak_pieces, speakable

BLOCK_BYTES = SAMPLE_RATE // 50 * 2  # 20 ms, mono PCM16
# A single user request may fetch facts, create/open a document, and open a tab.
MAX_TOOL_ROUNDS = 12
_VISUALIZER_RMS = 0.12
# Speech is played while it is made; this much in hand rides out a slow moment.
_HEAD_START_BYTES = SAMPLE_RATE * 2 * 2 // 5        # 0.4 s
# Made slower than this (about 0.7 s is normal here), something else is using the
# graphics card: gather four times as much first, or words would break up.
_HEAD_START_SECONDS = 1.0
_SYNTHESIS_SECONDS = 90         # one sentence: the local voice, then the Windows voice if that fails
_STALL_SECONDS = 10             # playback this much longer than the audio itself means a stuck device
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])[\"')\]]*\s+|\n+")
_SPOKEN_STYLE = (
    "\n이 답변은 화면에 표시되지 않고 음성 합성으로 읽힌다. 마크다운, 목록 기호, 표, 이모지, 링크 주소를 쓰지 않고 "
    "귀로 듣기 좋은 짧은 문장으로 말한다. 도구를 호출하기 전에 길게 설명하지 않는다."
)
_REFUSED = "죄송합니다. 이 요청은 도와드릴 수 없습니다."


class RealtimeError(RuntimeError):
    """A safe, user-readable failure with no server payload attached."""


class RealtimeCancelled(RealtimeError):
    """The current wake/session was cancelled; do not retry its actions."""


class RealtimeInterrupted(RealtimeError):
    """Only the current reply ended; the conversation is reusable."""


class RealtimeStandby(RealtimeError):
    """An accepted end-conversation command permanently ends this session."""


class RealtimeTimeout(RealtimeError):
    """A response deadline expired."""


def _notify(callback, *args):
    if callback is not None:
        try:
            callback(*args)
        except Exception:
            # UI/telemetry failure must not break playback or repeat an action.
            pass


def _level(pcm):
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples)) / 32768.0
    return min(1.0, rms / _VISUALIZER_RMS)


def split_sentences(buffer, limit=140):
    """Return (finished sentences, remainder) so speech can start mid-stream."""
    sentences, start = [], 0
    for match in _SENTENCE_END.finditer(buffer):
        sentence = buffer[start:match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    rest = buffer[start:]
    # A long clause without a full stop should not delay speech indefinitely.
    while len(rest) > limit:
        cut = max(rest.rfind(mark, 0, limit) for mark in (", ", " "))
        if cut <= 0:
            break
        sentences.append(rest[:cut + 1].strip())
        rest = rest[cut + 1:]
    return sentences, rest


class _Speech:
    """One sentence's sound: filled by the synthesis thread, emptied by playback."""

    def __init__(self, text, settings):
        self.text, self.settings = text, settings
        self.pieces = deque()
        self.size = 0                       # bytes made so far
        self.enough = _HEAD_START_BYTES     # bytes to have before playing
        self.done = self.failed = self.dropped = False

    def make(self):
        began = time.monotonic()
        try:
            for piece in () if self.dropped else speak_pieces(self.text, self.settings):
                if self.dropped:
                    break                   # leaving the loop hangs up on the voice model
                self.pieces.append(piece)
                if self.size < _HEAD_START_BYTES and time.monotonic() - began > _HEAD_START_SECONDS:
                    self.enough = _HEAD_START_BYTES * 4
                self.size += len(piece)
        except Exception:
            self.failed = True
        finally:
            self.done = True

    def ready(self):
        return self.done or self.size >= self.enough


class ClaudeDialogue:
    """Reusable, sequential turns; close the session on standby or cancellation.

    ``on_state`` receives thinking/speaking/working/listening. ``on_metric``
    receives (name, seconds). ``on_output_audio`` receives each PCM block just
    before it is played (the echo reference), and ``on_playback_state`` the
    actual output start/finish. Do not retry a failed reply automatically: a
    tool may already have performed its action.
    """

    def __init__(self, client, settings, tool_specs, execute_tool, cancelled,
                 on_level, on_state, on_metric=None, on_output_audio=None,
                 on_playback_state=None):
        self.client = client
        self.settings = dict(settings or {})
        self.options = request_options(self.settings)
        self.model = self.options["model"]
        self.tools = claude_tools(tool_specs)
        self.execute_tool = execute_tool
        self.cancelled = cancelled or (lambda: False)
        self.on_level = on_level
        self.on_state = on_state
        self.on_metric = on_metric
        self.on_output_audio = on_output_audio
        self.on_playback_state = on_playback_state
        # Optional predicate(name, result): True when a tool result needs no
        # spoken follow-up (e.g. a job was merely queued).
        self.quiet_tool_result = None
        self._quiet_lines = []
        self.join_quiet_lines = " ".join
        # Optional callback(sentence) as each sentence of the answer arrives,
        # and an optional predicate: True means answer in text only (no speech).
        self.on_sentence = None
        self.silent = None
        self._allowed_tools = {tool["name"] for tool in self.tools if isinstance(tool.get("name"), str)}
        instructions = self.settings.get("realtime_instructions", "")
        persona = self.settings.get("voice_persona", "")
        persona = "\n" + persona.strip() if isinstance(persona, str) and persona.strip() else ""
        # Sentences are synthesized ahead of playback so speech has no gaps. The
        # local voice server takes one at a time, so a second worker would only
        # leave one more unwanted sentence in its queue after an interruption.
        self._synth = ThreadPoolExecutor(max_workers=1 if self.settings.get("voice_engine") == "ming" else 2,
                                         thread_name_prefix="ina-speech")
        self._system = [{"type": "text", "text": str(instructions) + _SPOKEN_STYLE + persona,
                         "cache_control": {"type": "ephemeral"}}]
        context = self.settings.get("realtime_context", "")
        if isinstance(context, str) and context.strip():
            # Differs per conversation, so it comes after the cached part.
            self._system.append({"type": "text", "text": context})
        self._messages = []
        self._note = ""
        self._stop = threading.Event()
        self._standby = threading.Event()
        self._operation_lock = threading.RLock()
        self._interrupt_lock = threading.Lock()
        self._interrupted = threading.Event()
        self._reply_active = False
        self._speaker = None
        # Called between audio blocks and while waiting for speech: takes in
        # what Claude has written meanwhile (set for the length of a round).
        self._meanwhile = None
        self._state = None
        self._playback_end = 0.0
        self._deadline = math.inf
        self._opened = False
        # Tail of Ina's own words, in memory only, so the caller can recognise
        # them when the microphone hears the speaker.
        self.recent_speech = ""

    # ---- lifecycle -----------------------------------------------------
    def interrupt(self):
        """Signal a speaking/thinking turn from the mic thread; never do I/O.

        Return True only for a newly interrupted active reply.
        """
        with self._interrupt_lock:
            if (not self._reply_active or self._stop.is_set() or self._standby.is_set()
                    or self._interrupted.is_set()):
                return False
            self._interrupted.set()
        return True

    @property
    def alive(self):
        """Requests are stateless, so the session is usable until it is closed."""
        return not self._stop.is_set()

    def __enter__(self):
        return self.open()

    def __exit__(self, *_):
        self.close()

    def open(self):
        """Nothing to connect: validate the session and report it ready."""
        self._check_cancelled()
        if not self._opened:
            self._opened = True
            _notify(self.on_metric, "connect_seconds", 0.0)
        return self

    def close(self):
        """Abort playback and refuse further turns. Not reusable afterwards."""
        self._stop.set()
        self._synth.shutdown(wait=False, cancel_futures=True)
        try:
            self._finish_audio(abort=True)
        except Exception:
            pass

    def _seconds(self, name, default):
        value = float(self.settings.get(name, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite duration")
        return value

    def _check_cancelled(self):
        if self._standby.is_set():
            self.close()
            raise RealtimeStandby("대화를 마치고 로컬 호출 대기로 돌아갑니다.")
        if self._stop.is_set() or self.cancelled():
            self.close()
            raise RealtimeCancelled("음성 대화가 취소됐습니다.")

    def _check_interrupted(self):
        self._check_cancelled()
        if self._interrupted.is_set():
            raise RealtimeInterrupted("사용자가 말을 시작해 현재 응답을 멈췄습니다.")

    @staticmethod
    def _check_time(deadline, message="음성 응답 대기 시간이 초과됐습니다."):
        if time.monotonic() >= deadline:
            raise RealtimeTimeout(message)

    def _set_state(self, state):
        if state != self._state:
            self._state = state
            _notify(self.on_state, state)

    # ---- audio ---------------------------------------------------------
    def _write_audio(self, pcm):
        deadline = time.monotonic() + len(pcm) / 2 / SAMPLE_RATE + _STALL_SECONDS
        if self._speaker is None:
            import sounddevice as sd
            self._speaker = sd.RawOutputStream(
                device=self.settings.get("speaker_device", 3), samplerate=SAMPLE_RATE,
                channels=1, dtype="int16", blocksize=BLOCK_BYTES // 2, latency="low",
            )
            self._speaker.start()
            _notify(self.on_playback_state, True)
        for offset in range(0, len(pcm), BLOCK_BYTES):
            self._check_interrupted()
            self._check_time(deadline)
            block = pcm[offset:offset + BLOCK_BYTES]
            _notify(self.on_output_audio, block)
            self._check_interrupted()
            latency = max(0.0, float(getattr(self._speaker, "latency", 0.0)))
            playback_start = max(self._playback_end, time.monotonic() + latency)
            self._speaker.write(block)
            self._playback_end = playback_start + len(block) / 2 / SAMPLE_RATE
            self._set_state("speaking")
            _notify(self.on_level, _level(block))
            if self._meanwhile is not None:
                self._meanwhile()

    def _drain_audio(self):
        # Let the final buffered blocks reach the speaker while still listening
        # for interruption; stop() alone would block during that tail.
        while time.monotonic() < self._playback_end:
            self._check_interrupted()
            self._interrupted.wait(min(0.01, max(0.0, self._playback_end - time.monotonic())))
        self._check_interrupted()
        if not self._finish_audio():
            raise RealtimeError("음성 출력 장치를 정리하지 못했습니다.")

    def _finish_audio(self, abort=False):
        speaker, self._speaker = self._speaker, None
        success = True
        try:
            if speaker is not None:
                try:
                    speaker.abort() if abort else speaker.stop()
                except Exception:
                    success = False
                finally:
                    try:
                        speaker.close()
                    except Exception:
                        success = False
        finally:
            _notify(self.on_level, 0.0)
            if speaker is not None:
                _notify(self.on_playback_state, False)
        return success

    def _is_silent(self):
        try:
            return bool(self.silent is not None and self.silent())
        except Exception:
            return False

    def _prepare(self, sentence):
        """Start synthesizing a sentence now; returns its _Speech or None."""
        _notify(self.on_sentence, sentence)
        text = speakable(sentence)
        if not text or self._is_silent():
            return None
        speech = _Speech(text, self.settings)
        try:
            self._synth.submit(speech.make)
            return speech
        except RuntimeError:        # the session was closed meanwhile
            self._check_cancelled()
            raise RealtimeError("음성 합성에 실패했습니다.") from None

    def _say(self, prepared, timing):
        """Play one prepared sentence; a silent one (None) is skipped.

        The reply's time limit is for the model and its tools. Synthesis and
        playback have their own, so a long answer is never cut off for being long.
        """
        if prepared is None:
            return
        began = time.monotonic()
        try:
            self._play(prepared, timing, began + _SYNTHESIS_SECONDS)
        finally:
            prepared.dropped = True
            self._deadline += time.monotonic() - began

    def _play(self, speech, timing, deadline):
        begun, rest = False, b""
        while True:
            while not (speech.pieces if begun else speech.ready()) and not speech.done:
                self._check_interrupted()
                self._check_time(deadline)
                if self._meanwhile is not None:
                    self._meanwhile()
                self._interrupted.wait(0.01)
            self._check_interrupted()
            finished = speech.done              # read before emptying: nothing is added after it
            pcm = rest
            while speech.pieces:
                pcm += speech.pieces.popleft()
            if speech.failed:
                raise RealtimeError("음성 합성에 실패했습니다.")
            # Whole blocks only, until the last piece.
            whole = len(pcm) if finished else len(pcm) // BLOCK_BYTES * BLOCK_BYTES
            pcm, rest = pcm[:whole], pcm[whole:]
            if pcm:
                if not begun:
                    begun = True
                    self.recent_speech = (self.recent_speech + " " + speech.text)[-600:]
                    if timing["first"]:
                        timing["first"] = False
                        _notify(self.on_metric, "first_audio_seconds", time.monotonic() - timing["started"])
                self._write_audio(pcm)
                deadline = time.monotonic() + _SYNTHESIS_SECONDS
            if finished:
                return

    # ---- model ---------------------------------------------------------
    def _stream_round(self, allow_tools, timing):
        """Stream one model response, speaking sentences as they complete.

        Returns (final message, sentences spoken). The request runs on a helper
        thread so playback and interruption never wait on the network.
        """
        events, stop = queue.Queue(), threading.Event()
        request = dict(self.options, system=self._system, messages=list(self._messages),
                       cache_control={"type": "ephemeral"})     # what was already said is not read again
        if self.tools:
            request["tools"] = self.tools
            if not allow_tools:
                request["tool_choice"] = {"type": "none"}

        def read():
            try:
                with self.client.beta.messages.stream(**request) as stream:
                    for event in stream:
                        if stop.is_set():
                            return
                        if (getattr(event, "type", None) == "content_block_delta"
                                and getattr(event.delta, "type", None) == "text_delta"):
                            events.put(("text", event.delta.text))
                    events.put(("done", stream.get_final_message()))
            except Exception as error:
                events.put(("error", error))

        threading.Thread(target=read, name="ina-claude-stream", daemon=True).start()
        idle_timeout = self._seconds("realtime_idle_timeout", 30)
        idle_deadline = time.monotonic() + idle_timeout
        buffer, said, waiting, final, failure = "", [], deque(), None, None

        def take(timeout=0.0):
            """Take in everything that has arrived and start its synthesis.

            Also runs while a sentence plays, so the next one is ready when it
            ends. A failure is kept until the sentence in progress is finished.
            """
            nonlocal buffer, final, failure, idle_deadline
            while final is None and failure is None:
                try:
                    kind, value = events.get(timeout=timeout) if timeout else events.get_nowait()
                except queue.Empty:
                    return
                idle_deadline = time.monotonic() + idle_timeout
                if kind == "text":
                    sentences, buffer = split_sentences(buffer + value)
                elif kind == "done":
                    sentences, buffer, final = ([buffer] if buffer.strip() else []), "", value
                else:
                    failure = value
                    return
                for sentence in sentences:
                    waiting.append((sentence, self._prepare(sentence)))

        self._meanwhile = take
        try:
            while True:
                self._check_interrupted()
                self._check_time(self._deadline if final is not None else min(self._deadline, idle_deadline),
                                 "Claude 응답 대기 시간이 초과됐습니다.")
                take(timeout=0.0 if waiting else 0.02)
                if failure is not None:
                    raise self._failure(failure)
                if waiting:
                    if final is None and waiting[0][1] is not None and not waiting[0][1].ready():
                        self._interrupted.wait(0.01)
                        continue
                    sentence, prepared = waiting.popleft()
                    self._say(prepared, timing)
                    said.append(sentence)
                    idle_deadline = time.monotonic() + idle_timeout
                elif final is not None:
                    return final, said
        except RealtimeInterrupted:
            heard = " ".join(said).strip()
            self._note = ("[직전 답변은 사용자가 말을 시작해 중간에 끊겼습니다. "
                          + (f"사용자에게 들린 부분: \"{heard[-400:]}\"]" if heard else "아무 말도 들리지 않았습니다.]") + "\n")
            raise
        finally:
            self._meanwhile = None
            stop.set()
            # Nobody will hear these any more; the next answer must not queue
            # behind them at the voice model.
            for _, prepared in waiting:
                if prepared is not None:
                    prepared.dropped = True

    @staticmethod
    def _failure(error):
        """Map an SDK error to a safe message; never surface its payload."""
        import anthropic
        if isinstance(error, anthropic.APITimeoutError):
            return RealtimeTimeout("Claude 응답 대기 시간이 초과됐습니다.")
        if isinstance(error, anthropic.AuthenticationError):
            return RealtimeError("Claude API 키를 확인해 주세요.")
        if isinstance(error, anthropic.RateLimitError):
            return RealtimeError("Claude API 사용 한도에 걸렸습니다. 잠시 뒤 다시 시도해 주세요.")
        if isinstance(error, anthropic.APIConnectionError):
            return RealtimeError("Claude API에 연결하지 못했습니다.")
        return RealtimeError("Claude 응답을 받지 못했습니다.")

    def _run_tool(self, block):
        name, arguments = block.name, block.input
        if name not in self._allowed_tools:
            return "등록되지 않은 도구이므로 실행하지 않았습니다."
        if not isinstance(arguments, dict):
            return "도구 인수가 올바르지 않아 실행하지 않았습니다."
        self._set_state("working")
        self._check_interrupted()
        try:
            result = str(self.execute_tool(name, json.dumps(arguments, ensure_ascii=False)))
        except RealtimeStandby:
            # A control handoff, not a tool error to narrate: stop at once.
            self._standby.set()
            self.close()
            raise
        except Exception:
            result = "도구 실행에 실패했습니다. 실행 결과를 확인하지 못했습니다."
        self._check_cancelled()
        return result

    def _run_tools(self, calls):
        """Run a round's tool calls; return whether all of them were quiet.

        Every tool_use gets a result even when the user interrupts, so the
        history stays valid; calls that did not run say so. A quiet result may
        be a fixed sentence to say instead of asking the model to narrate; the
        sentences of a quiet round are left in ``self._quiet_lines``.
        """
        results, quiet, interrupted = [], self.quiet_tool_result is not None, None
        self._quiet_lines = []
        for block in calls:
            if interrupted is None:
                try:
                    # Finish a spoken acknowledgement before a slow action, so
                    # the microphone is not suppressing speech during the wait.
                    if self._speaker is not None and block.name != "end_conversation":
                        self._drain_audio()
                    result = self._run_tool(block)
                    if quiet:
                        try:
                            notice = self.quiet_tool_result(block.name, result)
                        except Exception:
                            notice = False
                        quiet = bool(notice)
                        if isinstance(notice, str) and notice.strip():
                            self._quiet_lines.append(notice.strip())
                except RealtimeInterrupted as error:
                    interrupted = error
            if interrupted is not None:
                result = json.dumps({"error": "interrupted", "executed": False,
                                     "message": "사용자가 말을 시작해 이 도구를 실행하지 않았습니다."}, ensure_ascii=False)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
        self._messages.append({"role": "user", "content": results})
        if interrupted is not None:
            raise interrupted
        return quiet

    def _announce(self, sentence, timing, spoken):
        """Say the program's own sentence and record it as the assistant's."""
        self._say(self._prepare(sentence), timing)
        spoken.append(sentence)
        self._messages.append({"role": "assistant", "content": sentence})

    def reply(self, audio=None, text=None, *, allow_tools=True, fallback=None):
        """Send one text turn and speak the response, returning what was said.

        ``fallback`` is said when the model answers with nothing at all.
        """
        if audio is not None:
            raise ValueError("Claude takes text; transcribe the audio first")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a nonempty string")
        with self._operation_lock:
            started = time.monotonic()
            self._deadline = started + self._seconds("realtime_total_timeout", 120)
            timing = {"first": True, "started": started}
            succeeded = preserved = False
            try:
                self.open()
                with self._interrupt_lock:
                    self._interrupted.clear()
                    self._reply_active = True
                self._playback_end = 0.0
                self._set_state("thinking")
                history = len(self._messages)
                self._messages.append({"role": "user", "content": self._note + text})
                self._note = ""
                spoken = []
                for tool_round in range(MAX_TOOL_ROUNDS + 1):
                    self._check_interrupted()
                    message, said = self._stream_round(allow_tools and tool_round < MAX_TOOL_ROUNDS, timing)
                    spoken.extend(said)
                    if message.stop_reason == "refusal":
                        # Leave no half turn behind: drop this request entirely.
                        del self._messages[history:]
                        self._say(self._prepare(_REFUSED), timing)
                        spoken = [_REFUSED]
                        break
                    content = message.content
                    if message.stop_reason != "tool_use" and tool_uses(message):
                        # Cut off (max_tokens) in the middle of a tool call. It is not
                        # run, and a call without a result would make every later
                        # request of this conversation invalid.
                        content = [block for block in content if getattr(block, "type", None) != "tool_use"]
                    if content:
                        self._messages.append({"role": "assistant", "content": content})
                    if message.stop_reason == "pause_turn":
                        continue
                    calls = tool_uses(message) if message.stop_reason == "tool_use" else []
                    if not calls:
                        break
                    if not allow_tools:
                        raise RealtimeError("결과 알림에서는 작업을 실행할 수 없습니다.")
                    if tool_round == MAX_TOOL_ROUNDS:
                        raise RealtimeError("한 번의 요청에서 실행할 수 있는 도구 횟수를 초과했습니다.")
                    if self._run_tools(calls):
                        # Every action only started work whose outcome is
                        # announced later; do not ask for a spoken narration.
                        # Say the program's own fixed notice, if there is one.
                        if self._quiet_lines:
                            self._announce(self.join_quiet_lines(self._quiet_lines), timing, spoken)
                        break
                    self._set_state("thinking")
                if fallback and not "".join(spoken).strip():
                    self._announce(fallback, timing, spoken)
                self._check_interrupted()
                self._drain_audio()
                with self._interrupt_lock:
                    if self._interrupted.is_set():
                        raise RealtimeInterrupted("사용자가 말을 시작해 현재 응답을 멈췄습니다.")
                    self._reply_active = False
                succeeded = True
                return "\n".join(spoken)
            except RealtimeInterrupted:
                self._finish_audio(abort=True)
                self._set_state("listening")
                preserved = True
                raise
            except RealtimeError:
                raise
            except Exception:
                self._check_cancelled()
                raise RealtimeError("음성 대화를 완료하지 못했습니다.") from None
            finally:
                with self._interrupt_lock:
                    self._reply_active = False
                    self._interrupted.clear()
                self._finish_audio(abort=not succeeded or self.cancelled())
                if not succeeded and not preserved:
                    self.close()
