"""infer_base.py must be vanilla MusicGen: identical tokens and waveforms to upstream under identical seeds.

    python -I -m tests.test_parity

Upstream (`MusicGen.get_pretrained` + `generate_with_chroma` / `generate`) and ours (`load_models` +
`MusicGenInference`) are loaded separately in one process, so our loader is covered as well.
"""
import math

import torch

from audiocraft.models import MusicGen
from common.seeding import seed_all
from infer_base import MusicGenInference, load_models

MODEL = "facebook/musicgen-melody"
TEXTS = ["a calm piano melody", "energetic synth-pop with a bright lead, driving drums and a deep bass line", "folk guitar"]


def tune(seconds: float, sr: int, channels: int) -> torch.Tensor:
    """A few sine notes -> waveform [C, T]."""
    t = torch.arange(int(seconds * sr)) / sr
    midi = torch.tensor([60, 64, 67, 72, 69, 65, 62, 71])[(t * 2).long() % 8]  # two notes per second
    wav = 0.5 * torch.sin(2 * math.pi * 440 * 2 ** ((midi - 69) / 12) * t)
    return torch.stack([wav * (0.9 ** c) for c in range(channels)])


def fingerprint() -> float:
    """One draw from the GPU generator: equal fingerprints mean both sides consumed the same random numbers."""
    return torch.rand(1, device="cuda").item()


def check_generation(upstream, models, n, seconds, cfg_coef, melody, seed):
    texts = TEXTS[:n]
    wavs = None
    if melody:
        sr, channels = melody
        wavs = [tune(seconds + 0.5 * i, sr, channels) for i in range(n)]  # unequal lengths

    upstream.set_generation_params(duration=seconds, cfg_coef=cfg_coef)
    seed_all(seed)
    if wavs is None:
        ref_wav, ref_tokens = upstream.generate(texts, return_tokens=True)
    else:
        ref_wav, ref_tokens = upstream.generate_with_chroma(texts, wavs, melody[0], return_tokens=True)
    ref_fp = fingerprint()

    sampler = MusicGenInference(models, duration=seconds, cfg_coef=cfg_coef)
    seed_all(seed)
    wav, tokens = sampler.generate(texts, wavs, melody[0] if melody else None, return_tokens=True)
    fp = fingerprint()

    ok = torch.equal(tokens, ref_tokens) and torch.equal(wav, ref_wav) and fp == ref_fp
    print(f"{'PASS' if ok else 'FAIL'}  B={n} {seconds:>4}s cfg={cfg_coef} melody={melody} "
          f"tokens_equal={torch.equal(tokens, ref_tokens)} wav_equal={torch.equal(wav, ref_wav)} rng_equal={fp == ref_fp}")
    return ok


def check_chroma_injection(models, seed=3):
    """Injecting the conditioner's own chromagram must reproduce the wav-path condition tensors exactly."""
    sampler = MusicGenInference(models)
    conditioner = sampler.lm.condition_provider.conditioners["self_wav"]
    texts, sr = TEXTS[:2], sampler.sample_rate
    wavs = [tune(10.0, sr, 1), tune(10.0, sr, 1).flip(-1)]

    seed_all(seed)
    via_wav = sampler.build_conditions(texts, melody_wavs=wavs, melody_sr=sr)
    seed_all(seed)
    with sampler.autocast():  # what the conditioner computes for [melodies | nulls]: demucs stems -> chroma
        stacked = torch.stack(wavs + [torch.zeros_like(w) for w in wavs]).to(sampler.device)
        chroma = conditioner._compute_wav_embedding(stacked, sr)[:2]
    via_chroma = sampler.build_conditions(texts, chroma=chroma)

    same = all(torch.equal(via_wav[k][0], via_chroma[k][0]) and torch.equal(via_wav[k][1], via_chroma[k][1])
               for k in via_wav)
    order = list(via_wav) == list(via_chroma) == ["description", "self_wav"]
    null_onehot_c = conditioner.output_proj.weight[:, 0] + conditioner.output_proj.bias  # embedding of "C"
    null_rows = via_wav["self_wav"][0][2:].float()
    null_is_c = torch.allclose(null_rows, null_onehot_c.float().expand_as(null_rows), atol=1e-2)
    ok = same and order
    print(f"{'PASS' if ok else 'FAIL'}  chroma injection == wav path: tensors_equal={same} key_order_ok={order} "
          f"chroma_frames={chroma.shape[1]} prefix={tuple(via_wav['self_wav'][0].shape)}")
    print(f"INFO  unconditional chroma rows equal the embedding of a constant one-hot 'C': {null_is_c}")
    return ok


def main():
    upstream = MusicGen.get_pretrained(MODEL)
    models = load_models(MODEL)
    results = [
        check_generation(upstream, models, n=1, seconds=4.0, cfg_coef=3.0, melody=(32000, 1), seed=0),
        check_generation(upstream, models, n=3, seconds=10.0, cfg_coef=1.5, melody=(44100, 2), seed=1),
        check_generation(upstream, models, n=2, seconds=4.0, cfg_coef=3.0, melody=None, seed=2),
        check_chroma_injection(models),
    ]
    assert all(results), "parity with upstream is broken"
    print("all parity checks passed")


if __name__ == "__main__":
    main()
