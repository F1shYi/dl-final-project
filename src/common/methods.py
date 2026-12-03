"""The sampling methods by name. One class per method, one file per class.

    static              a guidance rule
    static+zn           ... with the zero null
    static+zn+delay     ... and the melody delay
"""
import argparse
import importlib

import torch

METHODS = {  # guidance rules: each overrides `MusicGenInference.guide`
    "vanilla": "infer_base.MusicGenInference",  # MusicGen as released (Eq. 1 on fp16 logits)
    "static": "infer_static_cfg.StaticCFG",  # Eq. 1 with a constant scale: the baseline of every comparison
    "adaptive": "infer_adaptive_cfg.AdaptiveCFG",  # the proposal: the scale grows with the evidence of the step
    "capped": "infer_capped_cfg.CappedCFG",  # the proposal's rule reversed: the scale shrinks with the evidence
    "clipped": "infer_clipped_cfg.ClippedCFG",  # clipped CFG: the evidence of every token is bounded
    "dual": "exploration.infer_dual_cfg.DualCFG",  # diagnostics of docs/exploration
    "gated": "exploration.infer_gated_cfg.GatedCFG",
    "scheduled": "exploration.infer_scheduled_cfg.ScheduledCFG",
}
MIXINS = {  # "+name": a change of the conditions that combines with any guidance rule
    "zn": "infer_zero_null_cfg.ZeroNull",  # the unconditional branch gets the melody input it was trained with
    "delay": "infer_melody_delay.MelodyDelay",  # the melody is given one chroma frame late
}


def _load(path):
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


def parse(name):
    """'clipped+zn' -> ('clipped', ['zn']). A KeyError names an unknown rule or mixin."""
    rule, *mixins = name.split("+")
    unknown = [part for part, known in [(rule, METHODS)] + [(mixin, MIXINS) for mixin in mixins] if part not in known]
    if unknown:
        raise KeyError(unknown[0])
    return rule, mixins


def argument(name):
    """`type=` of a command-line option that takes a method name."""
    try:
        parse(name)
    except KeyError as unknown:
        raise argparse.ArgumentTypeError(f"unknown rule or mixin {unknown} in '{name}'") from None
    return name


def sampler_class(name):
    """'clipped' -> ClippedCFG;  'clipped+zn' -> class ZeroNullClippedCFG(ZeroNull, ClippedCFG)."""
    rule, mixins = parse(name)
    bases = [_load(MIXINS[mixin]) for mixin in reversed(mixins)] + [_load(METHODS[rule])]
    return bases[0] if len(bases) == 1 else type("".join(cls.__name__ for cls in bases), tuple(bases), {})


def build(name, models, wrap=None, **hparams):
    """Instantiate a sampler. A list-valued hyper-parameter becomes a per-codebook tensor of shape [K, 1].
    `wrap`: an optional function that extends the class first (the evaluation uses it to record traces)."""
    device = next(iter(models[0].parameters())).device
    hparams = {k: torch.tensor(v, device=device, dtype=torch.float32).view(-1, 1) if isinstance(v, (list, tuple)) else v
               for k, v in hparams.items()}
    cls = sampler_class(name)
    return (wrap(cls) if wrap else cls)(models, **hparams)
