"""Melody delay: the model is given the melody a little late.

Guidance makes a time-aligned melody arrive early, by a nearly constant amount. `MelodyDelay` compensates:
the melody of the conditional rows is moved `melody_delay` seconds later, in whole chroma frames of 0.128 s
(the first frame is held). It changes the conditions only, so it is a mixin that combines with any guidance
rule:  class MelodyDelayZeroNullStaticCFG(MelodyDelay, ZeroNull, StaticCFG).
"""
import torch


class MelodyDelay:
    melody_delay = 0.128  # seconds (one chroma frame)

    def build_conditions(self, texts, melody_wavs=None, melody_sr=None, chroma=None):
        cond = super().build_conditions(texts, melody_wavs, melody_sr, chroma)
        extractor = self.lm.condition_provider.conditioners["self_wav"].chroma
        frames = round(self.melody_delay * extractor.sample_rate / extractor.winhop)
        melody = cond["self_wav"][0][:len(texts)]  # rows [conditional | unconditional]: the conditional melody
        held, rest = melody[:, :1].expand(-1, frames, -1), melody[:, :melody.shape[1] - frames]
        melody.copy_(torch.cat([held, rest], dim=1))  # frame f now holds the melody of frame f - frames
        return cond
