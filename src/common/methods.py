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
    "capped": "exploration.infer_capped_cfg.CappedCFG",  # the proposal's rule reversed: the scale shrinks with the evidence
    "clipped": "exploration.infer_clipped_cfg.ClippedCFG",  # clipped CFG: the evidence of every token is bounded
    "hold": "infer_hold_cfg.HoldCFG",  # promotion hold: no promotion while the melody is about to change
    "dual_hold": "infer_dual_hold_cfg.DualHoldCFG",  # ... on the melody term, with separate text and melody scales
    "dual": "infer_dual_cfg.DualCFG",  # separate constant scales for text and melody (three branches)
    "gated": "exploration.infer_gated_cfg.GatedCFG",
    "scheduled": "exploration.infer_scheduled_cfg.ScheduledCFG",
    "local": "exploration.infer_local_cfg.LocalCFG",  # a scale per position from a local signal, up or down
    "split": "exploration.infer_split_cfg.SplitCFG",  # separate scales for promoted and suppressed candidates
    "plausible": "exploration.infer_plausible_cfg.PlausibleCFG",  # guidance only on plausible candidates
    "duallocal": "exploration.infer_dual_local_cfg.DualLocalCFG",  # separate scales, one of them local
    "dualscheduled": "exploration.infer_dual_scheduled_cfg.DualScheduledCFG",  # separate scales, melody scale scheduled
    "dualclipped": "exploration.infer_dual_clipped_cfg.DualClippedCFG",  # separate scales, melody evidence bounded
    "splitscheduled": "exploration.infer_split_scheduled_cfg.SplitScheduledCFG",  # promotion scale scheduled
    "splitlocal": "exploration.infer_split_local_cfg.SplitLocalCFG",  # promotion scale follows the step evidence
    "dualhold": "exploration.infer_dual_hold_cfg.DualHoldCFG",  # separate scales, melody promotion scheduled
    "holdclipped": "exploration.infer_hold_clipped_cfg.HoldClippedCFG",  # promotion hold + bounded promotion
    "dualholdclipped": "exploration.infer_dual_hold_clipped_cfg.DualHoldClippedCFG",  # ... with separate scales
    "dualsplitlocal": "exploration.infer_dual_split_local_cfg.DualSplitLocalCFG",  # ... following its evidence
}
MIXINS = {  # "+name": a change of the conditions that combines with any guidance rule
    "zn": "exploration.infer_zero_null_cfg.ZeroNull",  # the unconditional branch gets the melody input it was trained with
    "delay": "exploration.infer_melody_delay.MelodyDelay",  # the melody is given one chroma frame late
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
