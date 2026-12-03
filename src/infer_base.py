"""Vanilla MusicGen(-melody) inference, isolated in one file.

The inference path of Meta's audiocraft

    MusicGen.get_pretrained -> generate_with_chroma -> LMModel.generate -> LMModel._sample_next_token -> EnCodec decode

and nothing else. The networks (transformer LM, T5 / chroma conditioners, EnCodec) are imported untouched from
the clone in ./musicgen; with the same seed the generated tokens are identical to upstream (tests/test_parity.py).

A guidance method subclasses `MusicGenInference` and overrides one method, `guide()` -- see infer_adaptive_cfg.py.

Covered: text-to-music and text+melody-to-music up to the model's maximum duration (30 s), batched two-branch
classifier-free guidance, temperature / top-k / top-p sampling.
"""
import math
import pathlib
import sys

import torch

sys.path.append(str(pathlib.Path(__file__).resolve().parent / "musicgen"))  # the untouched audiocraft clone
from audiocraft.data.audio_utils import convert_audio  # noqa: E402
from audiocraft.models.builders import get_wrapped_compression_model  # noqa: E402
from audiocraft.models.loaders import load_compression_model, load_lm_model  # noqa: E402
from audiocraft.modules.conditioners import (  # noqa: E402
    ClassifierFreeGuidanceDropout, ConditioningAttributes, WavCondition)
from audiocraft.utils import utils  # noqa: E402


def load_models(name: str = "facebook/musicgen-melody", device: str = "cuda"):
    """Load `(lm, compression_model)` exactly as `MusicGen.get_pretrained` does.

    `device` must be the literal "cuda" or "cpu" (the conditioners pass it to `torch.autocast`); pick a GPU
    with CUDA_VISIBLE_DEVICES.
    """
    lm = load_lm_model(name, device=device)
    compression_model = load_compression_model(name, device=device)
    if "self_wav" in lm.condition_provider.conditioners:  # melody models: same switches as upstream
        lm.condition_provider.conditioners["self_wav"].match_len_on_eval = True
        lm.condition_provider.conditioners["self_wav"]._use_masking = False
    compression_model.eval()
    lm.eval()
    return lm, get_wrapped_compression_model(compression_model, lm.cfg)


class MusicGenInference:
    """Vanilla sampler. Hyper-parameters are class attributes; override them with keyword arguments."""

    duration = 30.0  # seconds to generate (<= 30)
    use_sampling, temp, top_k, top_p = True, 1.0, 250, 0.0  # upstream defaults
    cfg_coef = 3.0  # the constant guidance scale, lambda in Eq. (1)
    n_branches = 2  # CFG branches stacked along the batch: [conditional | unconditional]

    def __init__(self, models, **hparams):
        self.lm, self.compression_model = models
        for name, value in hparams.items():
            assert hasattr(self, name), f"unknown hyper-parameter: {name}"
            setattr(self, name, value)
        self.device = next(iter(self.lm.parameters())).device
        self.sample_rate = self.compression_model.sample_rate
        self.frame_rate = self.compression_model.frame_rate

    def autocast(self):
        """Upstream runs the language model under fp16 autocast on GPU."""
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type != "cpu")

    # ------------------------------------------------------------------ conditions
    @torch.no_grad()
    def build_conditions(self, texts, melody_wavs=None, melody_sr=None, chroma=None):
        """Condition tensors for the 2B rows [conditional | unconditional]  (head of `LMModel.generate`).

        texts:        list of B descriptions (str or None).
        melody_wavs:  optional list of B waveforms [C, T] at `melody_sr`; upstream path
                      (demucs vocals+other stems -> one-hot chromagram).
        chroma:       optional one-hot chromagram [B, T_c, 12], injected directly instead of `melody_wavs`.
        """
        def wav_condition(wav, length):
            return WavCondition(wav.to(self.device), torch.tensor([length], device=self.device),
                                sample_rate=[self.sample_rate], path=[None])

        attributes = []
        for i, text in enumerate(texts):
            attr = ConditioningAttributes(text={"description": text})
            if melody_wavs is None or melody_wavs[i] is None:
                attr.wav["self_wav"] = wav_condition(torch.zeros((1, 1, 1)), 0)  # upstream's "no melody"
            else:
                wav = convert_audio(melody_wavs[i], melody_sr, self.sample_rate, self.compression_model.channels)
                attr.wav["self_wav"] = wav_condition(wav[None], wav.shape[-1])
            attributes.append(attr)

        with self.autocast():
            null_attributes = ClassifierFreeGuidanceDropout(p=1.0)(attributes)  # drops text AND melody
            provider = self.lm.condition_provider
            cond = provider(provider.tokenize(attributes + null_attributes))
            if chroma is not None:  # write the given chromagram into the conditional rows
                conditioner = provider.conditioners["self_wav"]
                n = conditioner.chroma_len  # 235 frames = 30 s; shorter melodies are tiled, as upstream does
                chroma = chroma.repeat(1, math.ceil(n / chroma.shape[1]), 1)[:, :n]
                proj = conditioner.output_proj
                cond["self_wav"][0][:len(texts)] = proj(chroma.to(proj.weight))
        return cond

    # ------------------------------------------------------------------ one autoregressive step
    def predict(self, seq):
        """One LM forward over all CFG branches -> last-step logits [B, K, card], one tensor per branch."""
        logits = self.lm(torch.cat([seq] * self.n_branches), conditions=[], condition_tensors=self.cond)
        return logits[:, :, -1].split(seq.shape[0])

    def guide(self, cond_logits, uncond_logits):
        """Classifier-free guidance, Eq. (1):  log p~ = log p_u + lambda * (log p_c - log p_u).

        (Logits equal log-probabilities up to a per-distribution constant, which the softmax removes.)
        """
        return uncond_logits + (cond_logits - uncond_logits) * self.cfg_coef

    def sample(self, logits):
        """Draw the next token of every codebook from the guided logits -> [B, K, 1]."""
        if not (self.use_sampling and self.temp > 0.0):
            return torch.argmax(logits, dim=-1, keepdim=True)
        probs = torch.softmax(logits / self.temp, dim=-1)
        if self.top_p > 0.0:
            return utils.sample_top_p(probs, p=self.top_p)
        if self.top_k > 0:
            return utils.sample_top_k(probs, k=self.top_k)
        return utils.multinomial(probs, num_samples=1)

    # ------------------------------------------------------------------ autoregressive loop
    @torch.no_grad()
    def generate_tokens(self, cond, n_frames):
        """The loop of `LMModel.generate` -> codes [B, K, n_frames]."""
        lm, unknown = self.lm, -1
        self.cond = cond
        B = next(iter(cond.values()))[0].shape[0] // self.n_branches
        pattern = lm.pattern_provider.get_pattern(n_frames)  # delay pattern over the K codebooks
        codes = torch.full((B, lm.num_codebooks, n_frames), unknown, dtype=torch.long, device=self.device)
        seq, _, mask = pattern.build_pattern_sequence(codes, lm.special_token_id)  # seq [B, K, S], mask [K, S]
        with self.autocast(), lm.streaming():
            for step in range(1, seq.shape[-1]):  # at step s, codebook k predicts frame s - 1 - k
                logits = self.guide(*self.predict(seq[..., step - 1:step]))
                next_token = self.sample(logits)
                next_token[~mask[None, :, step:step + 1].expand(B, -1, -1)] = lm.special_token_id
                seq[..., step:step + 1] = torch.where(seq[..., step:step + 1] == unknown,
                                                      next_token, seq[..., step:step + 1])
        codes = pattern.revert_pattern_sequence(seq, special_token=unknown)[0][..., :n_frames]
        assert (codes >= 0).all() and (codes < lm.card).all()
        return codes

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def decode(self, tokens, chunk=32):
        """EnCodec decoding: codes [B, K, T] -> waveform [B, C, samples].

        Decoded in chunks: a very large batch overflows the 32-bit indexing of the decoder's padding."""
        return torch.cat([self.compression_model.decode(part, None) for part in tokens.split(chunk)])

    def generate(self, texts, melody_wavs=None, melody_sr=None, chroma=None, return_tokens=False):
        """`MusicGen.generate` / `generate_with_chroma`: text (+ melody) -> waveform [B, C, samples]."""
        cond = self.build_conditions(texts, melody_wavs, melody_sr, chroma)
        tokens = self.generate_tokens(cond, int(self.duration * self.frame_rate))
        wav = self.decode(tokens)
        return (wav, tokens) if return_tokens else wav
