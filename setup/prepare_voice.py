"""One-time local generation of the fixed wake greeting (no API call)."""

from contextlib import closing
from pathlib import Path
import wave

from voice.speech_synth import SAMPLE_RATE
from voice.voice_output import stream_pcm

READY_TEXT = "네, 말씀하세요."


def prepare_ready(client, settings, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(".tmp.wav")
    try:
        with wave.open(str(temporary), "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(2)
            recording.setframerate(SAMPLE_RATE)
            frames = 0
            with closing(stream_pcm(client, READY_TEXT, settings=settings)) as chunks:
                for chunk in chunks:
                    frames += len(chunk) // 2
                    if frames > SAMPLE_RATE * 10:
                        raise ValueError("Ready greeting exceeded ten seconds")
                    recording.writeframesraw(chunk)
        if frames < SAMPLE_RATE // 5:
            raise ValueError("Ready greeting was too short")
        temporary.replace(destination)
        return frames / SAMPLE_RATE
    finally:
        temporary.unlink(missing_ok=True)


def use_recorded_ready(source, destination):
    """Copy a recorded greeting into place instead of synthesizing one.

    The designed voice's own recording of the greeting is cleaner than a clone
    of it, so it is used as it is. Returns its length in seconds, or None when
    there is no usable recording (wrong format, or too short or long).
    """
    source, destination = Path(source), Path(destination)
    try:
        with wave.open(str(source), "rb") as recording:
            usable = (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) == (SAMPLE_RATE, 1, 2)
            frames = recording.getnframes()
    except (OSError, EOFError, wave.Error):
        return None
    if not usable or not SAMPLE_RATE // 5 <= frames <= SAMPLE_RATE * 10:
        return None
    temporary = destination.with_suffix(".tmp.wav")
    try:
        temporary.write_bytes(source.read_bytes())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return frames / SAMPLE_RATE


def main():
    # Secrets are used only by the SDK and are never printed or recorded here.
    from core.assistant_app import ROOT, load_settings
    settings = load_settings()
    if settings.get("voice_engine") == "ming":
        seconds = use_recorded_ready(ROOT / "tts-ming" / "voice" / "ready.wav", ROOT / "assets" / "ready.wav")
        if seconds:
            print(f"Ready greeting saved: original recording, duration={seconds:.2f}s")
            return 0
    seconds = prepare_ready(None, settings, ROOT / "assets" / "ready.wav")
    voice = settings.get("voice_name", "Heami")
    print(f"Ready greeting saved: voice={voice}, duration={seconds:.2f}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Ready greeting generation failed: {type(error).__name__}")
        raise SystemExit(1)
