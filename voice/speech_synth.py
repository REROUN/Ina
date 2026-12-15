"""Speech synthesis for Ina, always on this PC.

Claude returns text, so speech is produced here. ``synthesize`` returns mono
PCM16 at 48 kHz in memory; it opens no audio device and writes no file.
``speak_pieces`` yields the same speech while the local model is still making it.

voice_engine "ming" speaks with Ming-3.0-tts running on this PC's GPU (a small
loopback server in tts-ming/, started here on first use); nothing leaves the
PC. "sapi" is the built-in Windows voice. While the local model is still loading, or if
it fails, the built-in Windows voice speaks instead, so Ina always has a voice
and a "ming" setup never sends text off the PC. COM objects belong to the thread that created them, so
each thread gets its own.
"""

import re
import threading
from core.paths import ROOT

# The rate Windows mixes this PC's speakers at. Handing over speech at that rate
# keeps Windows from resampling it again on the way out.
SAMPLE_RATE = 48000
_SAFT_48KHZ_16BIT_MONO = 38
_SVSF_IS_NOT_XML = 16
_local = threading.local()
_MARKUP = re.compile(r"https?://\S+|[*_#`~|<>\[\]{}]+")
_SPACES = re.compile(r"\s+")


class SpeechUnavailable(RuntimeError):
    """Windows speech synthesis could not be used on this PC."""


def speakable(text):
    """Text as it should be read aloud: no links or formatting symbols."""
    return _SPACES.sub(" ", _MARKUP.sub(" ", text)).strip() if isinstance(text, str) else ""


_TRAILING_DOTS = re.compile(r"\s*(?:…|\.{2,})+\s*$")
_INNER_DOTS = re.compile(r"\s*(?:…|\.{2,})+\s*")
_SPACE_BEFORE_MARK = re.compile(r"\s+([!?.,])")
_REPEATED_MARKS = re.compile(r"([!?])[!?.]+")


def plain_ending(text):
    """One clean mark at the end of each sentence, for the local voice model.

    The model stretches the last syllables when a sentence ends in "..", "…",
    a mark after a space ("좋아요 !") or nothing at all: measured here, the
    same words then took up to a third longer to say.
    """
    text = _TRAILING_DOTS.sub(".", text.strip())
    text = _INNER_DOTS.sub(", ", text)
    text = _SPACE_BEFORE_MARK.sub(r"\1", text)
    text = _REPEATED_MARKS.sub(r"\1", text)
    if text and text[-1] not in ".!?" and any(character.isalnum() for character in text):
        text = text.rstrip(",;: ") + "."
    return text


def _voice(settings):
    wanted = str((settings or {}).get("voice_name", "Heami")).casefold()
    rate = (settings or {}).get("voice_rate", 1)
    rate = max(-10, min(10, rate)) if type(rate) is int else 1
    cached = getattr(_local, "voice", None)
    if cached is not None and cached[0] == (wanted, rate):
        return cached[1]
    try:
        import comtypes
        import comtypes.client
        comtypes.CoInitialize()
        voice = comtypes.client.CreateObject("SAPI.SpVoice")
        tokens = voice.GetVoices()
        for index in range(tokens.Count):
            token = tokens.Item(index)
            if wanted in token.GetDescription().casefold():
                voice.Voice = token
                break
        voice.Rate = rate
    except Exception:
        raise SpeechUnavailable("Windows 음성 합성을 사용할 수 없습니다.") from None
    _local.voice = ((wanted, rate), voice)
    return voice


_ming_lock = threading.Lock()
_ming_process = None
_ming_started = 0.0


def _ming_port(settings):
    port = (settings or {}).get("ming_port", 8765)
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("ming_port must be a port number")
    return port


def _ming_ready(settings, timeout=0.3):
    from urllib.request import urlopen
    try:
        with urlopen("http://127.0.0.1:%d/" % _ming_port(settings), timeout=timeout) as response:
            return response.status == 200
    except ValueError:
        raise
    except Exception:
        return False


def start_ming(settings=None):
    """Start the local speech server if it is not running; returns at once.

    Loading the model takes a little while, so call this when Ina starts.
    """
    global _ming_process, _ming_started
    import subprocess
    import time
    from pathlib import Path
    settings = settings or {}
    with _ming_lock:
        if _ming_process is not None and _ming_process.poll() is None:
            return True
        if time.monotonic() - _ming_started < 20 or _ming_ready(settings):
            return True
        root = ROOT
        python = Path(settings.get("ming_python", "C:/Users/user/anaconda3/envs/ina-ming/python.exe"))
        server = root / "tts-ming" / "ming_server.py"
        steps = settings.get("ming_steps", 7)
        if not python.is_file() or not server.is_file() or steps not in (5, 7, 8, 10, 12, 16):
            return False
        _ming_started = time.monotonic()
        try:
            _ming_process = subprocess.Popen(
                [str(python), str(server), "--model", str(root / "models" / "Ming-3.0-tts-0.5b"),
                 "--voice", str(root / "tts-ming" / "voice" / "voice.wav"),
                 "--voice-text", str(root / "tts-ming" / "voice" / "voice.txt"),
                 "--port", str(_ming_port(settings)), "--steps", str(steps), "--rate", str(SAMPLE_RATE)],
                cwd=str(server.parent), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            return False
        return True


def stop_ming():
    """Stop the server this process started (frees the GPU memory)."""
    global _ming_process
    with _ming_lock:
        process, _ming_process = _ming_process, None
    if process is not None and process.poll() is None:
        try:
            process.terminate()
        except OSError:
            pass


def _ask_ming(path, text, settings):
    """The local voice server's open response to ``text``."""
    import json
    from urllib.request import Request, urlopen
    settings = settings or {}
    port = _ming_port(settings)
    if not _ming_ready(settings):
        start_ming(settings)
        raise SpeechUnavailable("로컬 음성 모델이 아직 준비되지 않았습니다.")
    language = settings.get("speech_language", "ko")
    body = json.dumps({"text": plain_ending(text[:1000]), "language": language if language != "auto" else "ko"},
                      ensure_ascii=False).encode("utf-8")
    request = Request("http://127.0.0.1:%d%s" % (port, path), data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    return urlopen(request, timeout=float(settings.get("ming_timeout", 40)))


def _ming(text, settings):
    with _ask_ming("/speak", text, settings) as response:
        pcm = response.read()
    if len(pcm) < SAMPLE_RATE // 10 * 2:
        raise SpeechUnavailable("로컬 음성 모델이 소리를 돌려주지 않았습니다.")
    return pcm[:len(pcm) // 2 * 2]


def _ming_pieces(text, settings):
    """Yield the model's PCM while it is being made (frames: see ming_server.py)."""
    with _ask_ming("/stream", text, settings) as response:
        while True:
            head = response.read(4)
            size = int.from_bytes(head, "little")
            if len(head) == 4 and size == 0:
                return
            piece = response.read(size) if len(head) == 4 else b""
            if not piece or len(piece) < size:
                raise SpeechUnavailable("로컬 음성 모델의 소리가 중간에 끊겼습니다.")
            yield piece


def _quicken(samples, rate, speed):
    """Play ``samples`` ``speed`` times faster at the same pitch (WSOLA).

    Overlapping 30 ms frames are taken from the input faster than they are
    laid down, each one shifted by up to 10 ms to line up with the waveform
    already written. The first and last half frame are copied as they are, so
    the result joins seamlessly with the audio on either side.
    """
    import numpy as np
    frame = int(rate * 0.03) // 2 * 2
    hop, reach = frame // 2, int(rate * 0.01)
    if speed <= 1.01 or len(samples) < frame * 4:
        return samples
    window = np.hanning(frame + 1)[:frame].astype(np.float32)     # two overlapping halves add up to one
    opening = window.copy()
    opening[:hop] = 1.0
    out = np.zeros(len(samples) + frame, dtype=np.float32)
    out[:frame] = samples[:frame] * opening
    position = write = 0
    while True:
        ideal = int(round((write + hop) * speed))
        if ideal + reach + frame > len(samples):
            break
        write += hop
        low = max(0, ideal - reach)
        natural = samples[position + hop:position + hop + frame]
        match = np.correlate(samples[low:ideal + reach + frame], natural, "valid")
        position = low + int(np.argmax(match))
        out[write:write + frame] += samples[position:position + frame] * window
    if not write:
        return samples
    out[write + hop:write + frame] += samples[position + hop:position + frame] * (1 - window[hop:])
    return np.concatenate([out[:write + frame], samples[position + frame:]])


def tighten(pcm, rate=SAMPLE_RATE, lead=0.05, tail=0.25, fade=0.04, ending_speed=1.0, ending=0.45):
    """Trim the silence around a synthesized sentence and bound its last fade.

    The local model leaves uneven silence around each sentence (0.1-0.3 s
    before, about 0.3 s after) and sometimes lets the last sound die away for
    longer than its reference voice does. This keeps ``lead`` seconds before
    the first sound, ends the final die-away ``fade`` seconds after it has
    dropped 10 dB, and leaves ``tail`` seconds of silence. Only the quiet end
    of the last sound's own decay is shortened, so a soft final syllable is
    never cut off. ``ending_speed`` above 1 also says the last ``ending``
    seconds of the sentence that much faster, at the same pitch. With
    ``fade=None`` and ``ending_speed`` 1 only silence is removed: every sample
    of the speech itself comes out exactly as the model made it.
    """
    import numpy as np
    samples = np.frombuffer(pcm[:len(pcm) // 2 * 2], dtype=np.int16).astype(np.float32)
    hop = rate // 200                                   # 5 ms
    count = len(samples) // hop
    if count < 40:
        return pcm
    level = 10 * np.log10((samples[:count * hop].reshape(count, hop) ** 2).mean(axis=1) + 1.0)
    smooth = np.convolve(level, np.ones(3) / 3, mode="same")
    loudest = np.percentile(level, 95)
    if loudest < 20:                                    # nothing but silence
        return pcm
    heard = np.flatnonzero(level > loudest - 35)
    first, last = int(heard[0]), int(heard[-1])
    # Walk back from the end to the top of the last sound: the last loudness
    # peak that stands at least 3 dB above what comes before it.
    top, highest, index = last, smooth[last], last
    while index > first:
        index -= 1
        if smooth[index] > highest:
            top, highest = index, smooth[index]
        elif smooth[index] < highest - 3:
            break
    end, ramp = (last + 1) * hop, hop * 2 if fade is not None else 0
    quiet = np.flatnonzero(smooth[top:last + 1] < highest - 10)
    if fade is not None and quiet.size and (last + 1 - top - int(quiet[0])) * hop > int(rate * fade):
        ramp = int(rate * fade)
        end = (top + int(quiet[0])) * hop + ramp
    if fade is None:
        end = min(len(samples), end + int(rate * 0.03))    # the model's own last 30 ms of die-away, untouched
    start = max(0, first * hop - int(rate * lead))
    kept = samples[start:end].copy()
    span = min(int(rate * ending), (end - first * hop) // 2)
    if ending_speed > 1.01 and span > 0:
        kept = np.concatenate([kept[:-span], _quicken(kept[-span:], rate, min(float(ending_speed), 1.5))])
    ramp = min(ramp, len(kept))
    if ramp:
        kept[-ramp:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, ramp, dtype=np.float32)))
    return kept.round().astype(np.int16).tobytes() + bytes(int(rate * tail) * 2)


def tighten_pieces(pieces, rate=SAMPLE_RATE, lead=0.05, tail=0.25):
    """``tighten(fade=None)`` for speech that is still arriving.

    Starts ``lead`` seconds before the first sound. Quiet at the end is held
    back until more sound follows it, so only the silence after the sentence is
    dropped; a pause inside it is passed on as it is.
    """
    import numpy as np
    hop = rate // 200                                   # 5 ms, as in tighten
    samples, level = np.zeros(0, np.int16), np.zeros(0)
    sent = None
    for piece in pieces:
        samples = np.concatenate([samples, np.frombuffer(piece, dtype=np.int16)])
        count = len(samples) // hop
        fresh = samples[len(level) * hop:count * hop].astype(np.float32).reshape(-1, hop)
        level = np.concatenate([level, 10 * np.log10((fresh ** 2).mean(axis=1) + 1.0)])
        # Until a real voice has been heard there is nothing to measure silence against.
        if count < 40 or (loudest := np.percentile(level, 95)) < 45:
            continue
        heard = np.flatnonzero(level > loudest - 35)
        if sent is None:
            sent = max(0, int(heard[0]) * hop - int(rate * lead))
        end = min(len(samples), (int(heard[-1]) + 1) * hop + int(rate * 0.03))
        if end > sent:
            yield samples[sent:end].tobytes()
            sent = end
    if sent is None:
        yield tighten(samples.tobytes(), rate, lead, tail, fade=None)
    else:
        yield bytes(int(rate * tail) * 2)


def speak_pieces(text, settings=None):
    """Yield ``synthesize``'s speech in pieces, the first long before the last is made.

    If the local model fails, the whole sentence is said again from its start
    the way ``synthesize`` does it, so nothing of it is lost.
    """
    settings = settings or {}
    spoken = speakable(text)
    speed = settings.get("voice_ending_speed", 1.0)
    altered = isinstance(speed, (int, float)) and not isinstance(speed, bool) and speed > 1.01
    if spoken and settings.get("voice_engine", "sapi") == "ming" and not altered:      # that needs the whole sentence
        try:
            pieces = _ming_pieces(spoken, settings)
            yield from tighten_pieces(pieces) if settings.get("voice_tight_endings", True) else pieces
            return
        except ValueError:
            raise
        except Exception:
            pass
    yield synthesize(text, settings)


def synthesize(text, settings=None):
    """Return PCM16 mono 48 kHz speech for ``text`` (empty bytes for nothing to say)."""
    text = speakable(text)
    if not text:
        return b""
    if (settings or {}).get("voice_engine", "sapi") == "ming":
        try:
            pcm = _ming(text, settings)
            if pcm:
                if not (settings or {}).get("voice_tight_endings", True):
                    return pcm
                speed = (settings or {}).get("voice_ending_speed", 1.0)
                speed = speed if isinstance(speed, (int, float)) and not isinstance(speed, bool) else 1.0
                # At speed 1 the speech is left exactly as synthesized; only silence is cut.
                return tighten(pcm, ending_speed=speed, fade=0.04 if speed > 1.01 else None)
        except ValueError:
            raise
        except Exception:
            pass  # still loading or failed: the built-in Windows voice below
    voice = _voice(settings)
    try:
        import comtypes.client
        stream = comtypes.client.CreateObject("SAPI.SpMemoryStream")
        stream.Format.Type = _SAFT_48KHZ_16BIT_MONO
        voice.AudioOutputStream = stream
        voice.Speak(text[:4000], _SVSF_IS_NOT_XML)
        data = bytes(stream.GetData())
    except SpeechUnavailable:
        raise
    except Exception:
        _local.voice = None
        raise SpeechUnavailable("Windows 음성 합성에 실패했습니다.") from None
    return data[:len(data) // 2 * 2]
