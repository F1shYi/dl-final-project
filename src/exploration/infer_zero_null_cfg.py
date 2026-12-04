"""Zero null: the unconditional branch of CFG gets the melody input it was trained with.

MusicGen's public inference path feeds the unconditional branch a chromagram that is one-hot on pitch class C
in every frame (the arg-max of an all-zero chroma), whereas in training a dropped melody was a row of zeros.
`ZeroNull` zeroes the melody of the unconditional rows. It changes the conditions only, so it is a mixin that
combines with any guidance rule:  class ZeroNullClippedCFG(ZeroNull, ClippedCFG).
"""


class ZeroNull:
    def build_conditions(self, texts, melody_wavs=None, melody_sr=None, chroma=None):
        cond = super().build_conditions(texts, melody_wavs, melody_sr, chroma)
        cond["self_wav"][0][len(texts):] = 0  # rows [conditional | unconditional]: no melody in the unconditional rows
        return cond
