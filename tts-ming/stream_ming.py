"""Hand speech over while it is still being made.

The model writes speech 80 ms at a time and its decoder can continue from where
it stopped, so the first sound need not wait for the end of the sentence.
"""

import torch

PIECE = 6       # 80 ms steps decoded together; the user compared this setting by ear and chose it


class Resampled:
    """``resample`` (a torchaudio Resample) over pieces, as if over the whole."""

    def __init__(self, resample):
        from math import ceil, gcd
        common = gcd(resample.orig_freq, resample.new_freq)
        self.resample, self.old, self.new = resample, resample.orig_freq // common, resample.new_freq // common
        # Blocks of input the filter sees on either side of a sample.
        reach = ceil(resample.lowpass_filter_width * self.old / (min(self.old, self.new) * resample.rolloff))
        self.margin = ceil(reach / self.old) + 1
        self.kept, self.skip = torch.zeros(1, 0), 0     # input still needed; blocks of it already handed over

    def __call__(self, wave, last=False):
        self.kept = torch.cat([self.kept, wave], dim=1)
        blocks = self.kept.shape[1] // self.old - self.margin
        if not last and blocks <= self.skip:
            return wave[:, :0]
        out = self.resample(self.kept)[:, self.skip * self.new:None if last else blocks * self.new]
        drop = max(0, blocks - self.margin)
        self.kept, self.skip = self.kept[:, drop * self.old:], blocks - drop
        return out


def generate_in_pieces(model, emit, trim, *, prompt, text, piece=PIECE, **options):
    """``model.generate`` that also passes the sound to ``emit`` as it is made.

    ``trim`` cuts the silence after a fragment; only sound it would keep goes out.
    """
    made, sent, waiting = [], 0, []
    state, past = (None, None, None), None

    def decode(last):
        nonlocal sent, state, past
        latent = torch.cat(waiting, dim=1)
        waiting.clear()
        wave, state, past = model.audio.decode(latent, past_key_values=past, use_cache=True,
                                               stream_state=state, last_chunk=last)
        made.append(wave.float().cpu().reshape(1, -1))
        kept = trim(torch.cat(made, dim=1))
        if kept.shape[1] > sent:
            emit(kept[:, sent:])
            sent = kept.shape[1]

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for latent, _ in model.sample(prompt=prompt, text=text, **options):
            if len(waiting) == piece:           # one more has come, so this is not the last piece
                decode(False)
            waiting.append(latent)
        decode(True)
    return torch.cat(made, dim=1)
