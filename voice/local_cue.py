"""Play a bundled Korean ready cue locally, without any speech/API request."""

from array import array
import logging
import math
from pathlib import Path
import sys
import wave
from core.paths import ROOT


READY_WAV = ROOT / "assets" / "ready.wav"
VISUALIZER_RMS_REFERENCE = 0.12
LOGGER = logging.getLogger("ina")


def _rms_level(pcm):
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    return min(1.0, math.sqrt(sum(sample * sample for sample in samples) / len(samples)) / 32768.0)


def play_ready(cancelled=None, device=None, on_level=None, path=READY_WAV,
               on_output_audio=None):
    """Return True after playback, False on cancellation or unavailable audio.

    ``path`` defaults to the bundled ready WAV. Mono PCM16 at 16, 24 or 48 kHz is
    supported. ``on_level`` receives RMS-derived visualizer values for each
    20 ms block, using the same gain as spoken replies, and a final 0.0.
    Nothing is recorded, synthesized at runtime, or sent over the network.
    """
    cancelled = cancelled or (lambda: False)

    def level(value):
        if on_level is not None:
            try:
                on_level(value)
            except Exception as error:
                LOGGER.debug("Ready cue level callback failed (%s)", type(error).__name__)

    try:
        if cancelled():
            return False
        import sounddevice as sd

        with wave.open(str(path), "rb") as recording:
            sample_rate = recording.getframerate()
            if (
                recording.getnchannels() != 1 or recording.getsampwidth() != 2
                or sample_rate not in (16000, 24000, 48000) or recording.getcomptype() != "NONE"
            ):
                LOGGER.warning("Ready cue has an unsupported audio format")
                return False
            if recording.getnframes() == 0:
                LOGGER.warning("Ready cue is empty")
                return False
            if cancelled():
                return False
            frames_per_block = sample_rate // 50

            # The context drains the final samples before reporting completion.
            with sd.RawOutputStream(
                device=device, samplerate=sample_rate, channels=1, dtype="int16",
                blocksize=frames_per_block,
            ) as speaker:
                while True:
                    if cancelled():
                        speaker.abort()
                        return False
                    pcm = recording.readframes(frames_per_block)
                    if not pcm:
                        break
                    if on_output_audio is not None:
                        try:
                            on_output_audio(pcm, sample_rate)
                        except Exception as error:
                            LOGGER.debug("Ready cue reference callback failed (%s)", type(error).__name__)
                    speaker.write(pcm)
                    level(min(1.0, _rms_level(pcm) / VISUALIZER_RMS_REFERENCE))
                if cancelled():
                    speaker.abort()
                    return False
        return True
    except Exception as error:
        LOGGER.warning("Local ready cue unavailable (%s)", type(error).__name__)
        return False
    finally:
        level(0.0)
