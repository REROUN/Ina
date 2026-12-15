"""Short fixed lines in Ina's local voice, as blocks of PCM (used by prepare_voice)."""

from voice.speech_synth import SAMPLE_RATE, synthesize


def stream_pcm(client, text, *, settings=None, cancelled=None):
    """Yield complete PCM16 blocks <=20ms. ``client`` is unused: speech is local."""
    cancelled = cancelled or (lambda: False)
    if cancelled() or not isinstance(text, str) or not text.strip():
        return
    pcm = synthesize(text, settings)
    block = SAMPLE_RATE // 50 * 2
    for offset in range(0, len(pcm), block):
        if cancelled():
            return
        yield pcm[offset:offset + block]
