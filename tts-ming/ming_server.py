"""Local speech server for Ina: Ming-3.0-tts on this PC's GPU, loopback only.

Runs in its own Python environment (ina-ming) so its PyTorch stack stays apart
from Ina's. Ina posts a sentence to http://127.0.0.1:<port>/speak and receives
mono PCM16 at the rate given by --rate (48 kHz by default). /stream returns the
same speech while it is being made, in frames: a 4-byte little-endian length and
that many bytes, ended by a frame of length 0. Nothing is written to disk and nothing leaves this PC.

    python ming_server.py --model <model dir> --voice <reference.wav> --voice-text <its transcript>
"""

import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Ming-3.0-tts"))

# Flow steps per audio patch, in 1/32 units of the flow's time. The model's own
# 6-step table ends with one jump across half the flow (16 -> 32); on this voice
# that changed the timbre and added a metallic ring. These tables keep the last
# stretch in even strides, so 7 steps stay close to the 10-step sound.
SCHEDULES = {
    5: [0, 4, 8, 16, 24, 32],
    7: [0, 2, 4, 8, 14, 20, 26, 32],
    8: [0, 2, 4, 6, 8, 14, 20, 26, 32],
    10: [0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32],
    12: [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32],
    16: [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
}
_LANGUAGES = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese",
              "de": "German", "fr": "French", "es": "Spanish"}


def run_at_full_speed():
    """Opt out of Windows power throttling (EcoQoS).

    This server has no window, so Windows may keep it on slow, efficient cores;
    measured here, that made synthesis about four times slower.
    """
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetProcessInformation.restype = wintypes.BOOL
        # ProcessPowerThrottling = 4; control EXECUTION_SPEED (1) with state 0 = never throttle.
        state = PowerThrottling(1, 1, 0)
        return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
    except (AttributeError, OSError):
        return False


class Speaker:
    def __init__(self, model_dir, voice, voice_text, device, steps, rate):
        import soundfile
        import torch
        import torchaudio
        from loguru import logger
        logger.remove()     # the model logs every prompt; nothing is kept here

        def load(path, **_):
            # torchaudio's own loader needs an extra codec package on Windows.
            data, rate = soundfile.read(path, dtype="float32", always_2d=True)
            return torch.from_numpy(data.T.copy()), rate

        torchaudio.load = load
        import fm.CFM as cfm
        import fm.flowloss as flowloss
        original = flowloss.FlowLoss.sample
        schedule = SCHEDULES[steps]
        # Kept on the GPU: a recorded step (fast_ming) may not copy from the CPU.
        cfm.get_epss_timesteps = lru_cache(lambda n, device, dtype: torch.tensor(schedule, device=device, dtype=dtype) / 32)

        def sample(head, z, latent_history, cfg=1.0, patch_size=1, sigma=0.25, temperature=0, **_):
            # Fewer flow steps than the default 10 keeps synthesis near real time on a laptop GPU.
            return original(head, z, latent_history, cfg, patch_size, sigma=sigma,
                            temperature=temperature, steps=len(schedule) - 1)

        flowloss.FlowLoss.sample = sample
        from ming_tts import MingTTS
        self.torch, self.torchaudio = torch, torchaudio
        # pynini (text normalization) has no reliable Windows build; Ina sends
        # plain sentences, so the model's own reading of numbers is used.
        self.model = MingTTS(str(model_dir), device=device, text_normalization=False)
        self.voice, self.voice_text = str(voice), voice_text
        # A long Kaiser-windowed filter: the default short one leaves audible
        # roughness in the top octave of a 44.1 kHz voice.
        self.resample = torchaudio.transforms.Resample(
            self.model.sample_rate, rate, lowpass_filter_width=64, rolloff=0.95,
            resampling_method="sinc_interp_kaiser", beta=14.769656459379492)
        self.lock = threading.Lock()
        self.speak("네.", "ko")       # load the voice and warm the GPU before the first real sentence
        from fast_ming import speed_up
        speed_up(self.model.model, len(schedule) - 1)
        self.stream("네.", "ko", lambda pcm: None)

    def _synthesize(self, text, language):
        language = _LANGUAGES.get(language, "Korean")
        # Chinese and English need no language tag; the others use MULTILINGUAL.
        task = "TTS" if language in ("Chinese", "English") else "MULTILINGUAL"
        return self.model.synthesize(
            task=task, text=text, language_id=language, prompt_wav_path=self.voice,
            prompt_text=self.voice_text, use_spk_emb=True, max_length=60)

    def _pcm(self, wave):
        return (wave.clamp(-1, 1)[0] * 32767).round().to(self.torch.int16).numpy().tobytes()

    def speak(self, text, language):
        with self.lock:
            wave = self._synthesize(text, language)
        return self._pcm(self.resample(wave.detach().float().cpu()))

    def stream(self, text, language, send):
        """Pass speech to ``send`` as it is made; an error raised there stops the work."""
        from ming_tts import trim_trailing_silence
        from stream_ming import Resampled, generate_in_pieces
        model, rate = self.model.model, self.model.sample_rate
        resampled = Resampled(self.resample)

        def emit(wave, last=False):
            pcm = self._pcm(resampled(wave, last))
            if pcm:
                send(pcm)

        with self.lock:
            model.generate = lambda **options: generate_in_pieces(
                model, emit, lambda wave: trim_trailing_silence(wave, rate), **options)
            try:
                self._synthesize(text, language)
            finally:
                del model.generate          # back to the model's own method
        emit(self.torch.zeros(1, 0), last=True)


def serve(speaker, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, b'{"ready": true}', "application/json")

        def _stream(self, text, language):
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()

            def send(pcm):
                self.wfile.write(len(pcm).to_bytes(4, "little") + pcm)

            try:
                speaker.stream(text, language, send)
                send(b"")
            except Exception:
                # Ina hung up (interrupted), or the model failed. Closing without
                # the final empty frame tells her the sentence is not complete.
                pass

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.path not in ("/speak", "/stream") or not 0 < length <= 64_000:
                    raise ValueError("bad request")
                request = json.loads(self.rfile.read(length))
                text = request.get("text")
                if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                    raise ValueError("bad text")
                if self.path == "/stream":
                    return self._stream(text.strip(), request.get("language", "ko"))
                started = time.perf_counter()
                pcm = speaker.speak(text.strip(), request.get("language", "ko"))
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm)))
                self.send_header("X-Seconds", "%.3f" % (time.perf_counter() - started))
                self.end_headers()
                self.wfile.write(pcm)
            except ValueError:
                self._send(400, b'{"error": "bad_request"}', "application/json")
            except Exception as error:
                self._send(500, json.dumps({"error": type(error).__name__}).encode(), "application/json")

    # Loopback only: never reachable from another machine.
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("ready", port, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--voice-text", required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=7, choices=tuple(SCHEDULES))
    parser.add_argument("--rate", type=int, default=48000, choices=(24000, 44100, 48000))
    arguments = parser.parse_args()
    run_at_full_speed()
    text = Path(arguments.voice_text)
    serve(Speaker(arguments.model, arguments.voice,
                  text.read_text(encoding="utf-8").strip() if text.is_file() else arguments.voice_text,
                  arguments.device, arguments.steps, arguments.rate), arguments.port)
