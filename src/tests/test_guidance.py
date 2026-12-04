"""Checks of the guidance rules, of the condition mixins and of the trace bookkeeping.

    python -I -m tests.test_guidance
"""
from collections import defaultdict
from types import SimpleNamespace

import torch

from common import methods
from common.seeding import seed_all
from eval.tracing import Traced, traced
from infer_dual_cfg import DualCFG
from exploration.infer_dual_clipped_cfg import DualClippedCFG
from exploration.infer_dual_local_cfg import DualLocalCFG
from exploration.infer_dual_split_local_cfg import DualSplitLocalCFG
from exploration.infer_dual_hold_clipped_cfg import DualHoldClippedCFG
from exploration.infer_gated_cfg import GatedCFG
from exploration.infer_hold_clipped_cfg import HoldClippedCFG
from exploration.infer_local_cfg import LocalCFG
from exploration.infer_plausible_cfg import PlausibleCFG
from exploration.infer_scheduled_cfg import ScheduledCFG
from exploration.infer_split_cfg import SplitCFG
from exploration.infer_split_local_cfg import SplitLocalCFG
from infer_adaptive_cfg import AdaptiveCFG
from infer_base import MusicGenInference, load_models
from infer_dual_hold_cfg import DualHoldCFG
from infer_hold_cfg import HoldCFG
from exploration.infer_capped_cfg import CappedCFG
from exploration.infer_clipped_cfg import ClippedCFG
from infer_static_cfg import StaticCFG

K, CARD = 4, 2048


def bare(cls, **hparams):
    """A traced sampler without networks, enough to call `guide` on given logits and read what it did."""
    cls = traced(cls)
    sampler = cls.__new__(cls)
    sampler.lm, sampler._steps = SimpleNamespace(num_codebooks=K), defaultdict(list)
    for name, value in hparams.items():
        setattr(sampler, name, value)
    return sampler


def probs(logits):
    return torch.softmax(logits.float(), dim=-1)


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return bool(ok)


def formula_checks():
    torch.manual_seed(0)
    c = (4 * torch.randn(8, K, CARD)).half().float()  # logits as the fp16 model emits them
    u = (c + 1.5 * torch.randn(8, K, CARD) * (torch.rand(8, K, 1) < 0.5)).half().float()  # half the rows: p_u == p_c
    static = lambda lam: probs(u + (c - u) * lam)  # Eq. (1) as in infer_base.py
    out = []

    out.append(check("lambda_max = 1 gives the conditional distribution",
                     torch.allclose(probs(bare(AdaptiveCFG, lambda_max=1.0, tau=1.0).guide(c, u)), probs(c), atol=1e-6)))
    out.append(check("tau -> infinity gives the conditional distribution",
                     torch.allclose(probs(bare(AdaptiveCFG, lambda_max=5.0, tau=1e12).guide(c, u)), probs(c), atol=1e-5)))
    a = bare(AdaptiveCFG, lambda_max=5.0, tau=1e-12)
    p = probs(a.guide(c, u))
    informative = a._steps["s"][0].squeeze(-1) > 1e-6  # rows where p_c != p_u
    out.append(check("tau -> 0 gives static CFG at lambda_max",
                     torch.allclose(p[informative], static(5.0)[informative], atol=1e-4)
                     and torch.allclose(p[~informative], probs(c)[~informative], atol=1e-4)))
    a = bare(AdaptiveCFG, lambda_max=6.0, tau=0.7)
    a.guide(c, u)
    s, lam = a._steps["s"][0].squeeze(-1), a._steps["lam"][0].squeeze(-1)[informative]  # read off the rule's output
    categorical = torch.distributions.Categorical
    kl = torch.distributions.kl_divergence(categorical(logits=c), categorical(logits=u))
    out.append(check("s_t equals KL(p_c || p_u)", torch.allclose(s, kl, atol=1e-4)))
    out.append(check("the proposal applies lambda_t = 1 + (lambda_max - 1) min(1, s_t / tau), inside [1, lambda_max]",
                     torch.allclose(lam, (1 + 5.0 * (s / 0.7).clamp(0, 1))[informative], atol=1e-4)
                     and lam.min() >= 1 - 1e-4 and lam.max() <= 6 + 1e-4))
    shift = torch.randn(8, K, 1)
    out.append(check("guided distribution is invariant to logit offsets",
                     torch.allclose(probs(bare(AdaptiveCFG, lambda_max=6.0, tau=0.7).guide(c + shift, u - shift)),
                                    probs(bare(AdaptiveCFG, lambda_max=6.0, tau=0.7).guide(c, u)), atol=1e-5)))
    tau_k = torch.tensor([0.2, 0.5, 1.0, 2.0]).view(K, 1)
    a = bare(AdaptiveCFG, lambda_max=6.0, tau=tau_k)
    a.guide(c, u)
    expected = 1 + 5.0 * (a._steps["s"][0] / tau_k).clamp(0, 1)
    out.append(check("per-codebook tau broadcasts",
                     torch.allclose(a._steps["lam"][0][informative], expected[informative], atol=1e-4)))
    a = bare(CappedCFG, lambda_max=6.0, tau=tau_k)
    a.guide(c, u)
    expected = 6.0 - 5.0 * (a._steps["s"][0] / tau_k).clamp(0, 1)
    out.append(check("the reversed rule applies lambda_t = lambda_max - (lambda_max - 1) min(1, s_t / tau)",
                     torch.allclose(a._steps["lam"][0][informative], expected[informative], atol=1e-4)))
    out.append(check("StaticCFG equals the vanilla combine",
                     torch.allclose(probs(bare(StaticCFG, cfg_coef=3.0).guide(c, u)), static(3.0), atol=1e-5)))

    # the explored variants reduce to static CFG (or to the conditional model) at the ends of their ranges
    same = lambda sampler, target: torch.allclose(probs(sampler.guide(c, u)), target, atol=1e-4)
    out.append(check("ClippedCFG with an infinite clip is static CFG",
                     same(bare(ClippedCFG, cfg_coef=3.0, clip=float("inf")), static(3.0))))
    clipped = bare(ClippedCFG, cfg_coef=3.0, clip=0.0).guide(c, u)
    d = torch.log_softmax(c, -1) - torch.log_softmax(u, -1)
    out.append(check("ClippedCFG with clip = 0 only suppresses: favoured tokens keep their conditional log-odds",
                     torch.allclose((clipped - torch.log_softmax(c, -1))[d >= 0], torch.zeros(()), atol=1e-5)
                     and bool(((clipped - torch.log_softmax(c, -1))[d < 0] < 0).all())))
    out.append(check("CappedCFG: tau -> infinity is static CFG at lambda_max, tau -> 0 is the conditional model",
                     same(bare(CappedCFG, lambda_max=3.0, tau=1e12), static(3.0))
                     and torch.allclose(probs(bare(CappedCFG, lambda_max=3.0, tau=1e-12).guide(c, u))[informative],
                                        probs(c)[informative], atol=1e-4)))
    out.append(check("GatedCFG guiding every token is static CFG; guiding none is the conditional model",
                     same(bare(GatedCFG, cfg_coef=3.0, keep="high", threshold=-1.0), static(3.0))
                     and same(bare(GatedCFG, cfg_coef=3.0, keep="low", threshold=-1.0), probs(c))))
    local = lambda **kw: probs(bare(LocalCFG, **kw).guide(c, u))
    out.append(check("LocalCFG contains the proposal's rule and its reverse",
                     torch.allclose(local(signal="evidence", lo=0.0, hi=0.7, lam_lo=1.0, lam_hi=6.0),
                                    probs(bare(AdaptiveCFG, lambda_max=6.0, tau=0.7).guide(c, u)), atol=1e-5)
                     and torch.allclose(local(signal="evidence", lo=0.0, hi=tau_k, lam_lo=6.0, lam_hi=1.0),
                                        probs(bare(CappedCFG, lambda_max=6.0, tau=tau_k).guide(c, u)), atol=1e-5)))
    out.append(check("LocalCFG with equal scales is static CFG for every signal; a hard gate uses both scales",
                     all(torch.allclose(local(signal=sig, lo=0.1, hi=0.5, lam_lo=3.0, lam_hi=3.0), static(3.0), atol=1e-4)
                         for sig in ("evidence", "entropy", "confidence"))
                     and torch.allclose(local(signal="entropy", lo=-1.0, hi=-1.0, lam_lo=1.0, lam_hi=3.0), static(3.0), atol=1e-4)
                     and torch.allclose(local(signal="entropy", lo=1e9, hi=1e9, lam_lo=1.0, lam_hi=3.0), probs(c), atol=1e-5)))
    out.append(check("SplitCFG: equal scales are static CFG; lam_up = 1 is ClippedCFG with clip = 0",
                     same(bare(SplitCFG, lam_up=3.0, lam_down=3.0), static(3.0))
                     and same(bare(SplitCFG, lam_up=1.0, lam_down=3.0), probs(bare(ClippedCFG, cfg_coef=3.0, clip=0.0).guide(c, u)))))
    out.append(check("SplitLocalCFG with equal promotion scales is SplitCFG",
                     same(bare(SplitLocalCFG, lo=0.0, hi=0.3, lam_lo=2.0, lam_hi=2.0, lam_down=3.0),
                          probs(bare(SplitCFG, lam_up=2.0, lam_down=3.0).guide(c, u)))))
    plausible = bare(PlausibleCFG, cfg_coef=3.0, alpha=0.05).guide(c, u)
    kept = torch.log_softmax(c, -1) >= torch.log_softmax(c, -1).max(-1, keepdim=True).values + torch.log(torch.tensor(0.05))
    out.append(check("PlausibleCFG: alpha = 0 is static CFG; implausible candidates keep their conditional log-odds",
                     same(bare(PlausibleCFG, cfg_coef=3.0, alpha=0.0), static(3.0))
                     and torch.allclose((plausible - torch.log_softmax(c, -1))[~kept], torch.zeros(()), atol=1e-6)
                     and torch.allclose((plausible - torch.log_softmax(c, -1))[kept], (2.0 * d)[kept], atol=1e-4)))
    t = (u + 0.5 * torch.randn(8, K, CARD)).half().float()  # a text-only branch
    same_dual = lambda lam, target, atol: torch.allclose(
        probs(bare(DualCFG, lam_text=lam, lam_melody=lam).guide(c, t, u)), target, atol=atol)
    out.append(check("DualCFG with equal scales is static CFG; with unit scales it is the conditional model",
                     same_dual(3.0, static(3.0), 1e-4) and same_dual(1.0, probs(c), 1e-5)))
    dual = lambda **kw: probs(bare(DualLocalCFG, **kw).guide(c, t, u))
    plain = lambda lt, lm: probs(bare(DualCFG, lam_text=lt, lam_melody=lm).guide(c, t, u))
    out.append(check("DualLocalCFG with equal local scales is DualCFG, for the melody and for the text term",
                     torch.allclose(dual(term="melody", signal="evidence", lo=0.0, hi=0.3, lam_lo=2.0, lam_hi=2.0, lam_text=3.0),
                                    plain(3.0, 2.0), atol=1e-4)
                     and torch.allclose(dual(term="text", signal="entropy", lo=1.0, hi=4.0, lam_lo=4.0, lam_hi=4.0, lam_melody=1.5),
                                        plain(4.0, 1.5), atol=1e-4)
                     and torch.allclose(dual(term="melody", signal="evidence", lo=1e9, hi=1e9, lam_lo=1.0, lam_hi=5.0, lam_text=3.0),
                                        plain(3.0, 1.0), atol=1e-4)))
    out.append(check("DualSplitLocalCFG: equal scales are DualCFG; promotion scale 1 is DualClippedCFG with clip = 0",
                     torch.allclose(probs(bare(DualSplitLocalCFG, lam_text=3.0, lam_melody=2.0, lam_lo=2.0, lam_hi=2.0).guide(c, t, u)),
                                    plain(3.0, 2.0), atol=1e-4)
                     and torch.allclose(probs(bare(DualSplitLocalCFG, lam_text=3.0, lam_melody=2.0, lam_lo=1.0, lam_hi=1.0).guide(c, t, u)),
                                        probs(bare(DualClippedCFG, lam_text=3.0, lam_melody=2.0, clip=0.0).guide(c, t, u)), atol=1e-4)))
    out.append(check("DualClippedCFG with an infinite clip is DualCFG",
                     torch.allclose(probs(bare(DualClippedCFG, lam_text=3.0, lam_melody=2.0, clip=float("inf")).guide(c, t, u)),
                                    plain(3.0, 2.0), atol=1e-4)))

    def held(cls, everywhere, *logits, **hparams):  # a hold rule with the promotion held at every position, or at none
        sampler = bare(cls, **hparams)
        sampler._held, sampler._step = torch.full((8, K, 2), everywhere), 0
        return probs(sampler.guide(*logits))

    clipped = lambda lam, clip: probs(bare(ClippedCFG, cfg_coef=lam, clip=clip).guide(c, u))
    out.append(check("HoldCFG: no held position is static CFG; held with lam_hold = 1 only suppresses (ClippedCFG, clip = 0)",
                     torch.allclose(held(HoldCFG, False, c, u, cfg_coef=3.0), static(3.0), atol=1e-4)
                     and torch.allclose(held(HoldCFG, True, c, u, cfg_coef=3.0, lam_hold=3.0), static(3.0), atol=1e-4)
                     and torch.allclose(held(HoldCFG, True, c, u, cfg_coef=3.0, lam_hold=1.0), clipped(3.0, 0.0), atol=1e-4)))
    out.append(check("DualHoldCFG: no held position is DualCFG; equal scales are HoldCFG",
                     torch.allclose(held(DualHoldCFG, False, c, t, u, lam_text=3.0, lam_melody=2.0), plain(3.0, 2.0), atol=1e-4)
                     and torch.allclose(held(DualHoldCFG, True, c, t, u, lam_text=3.0, lam_melody=2.0, lam_hold=2.0),
                                        plain(3.0, 2.0), atol=1e-4)))
    out.append(check("HoldClippedCFG: an infinite clip is HoldCFG; no held position is ClippedCFG",
                     torch.allclose(held(HoldClippedCFG, True, c, u, cfg_coef=3.0, clip=float("inf")),
                                    held(HoldCFG, True, c, u, cfg_coef=3.0), atol=1e-5)
                     and torch.allclose(held(HoldClippedCFG, False, c, u, cfg_coef=6.0, clip=0.1), clipped(6.0, 0.1), atol=1e-4)))
    out.append(check("DualHoldClippedCFG: an infinite clip is DualHoldCFG; no held position is DualClippedCFG",
                     torch.allclose(held(DualHoldClippedCFG, True, c, t, u, lam_text=3.0, lam_melody=6.0, clip=float("inf")),
                                    held(DualHoldCFG, True, c, t, u, lam_text=3.0, lam_melody=6.0), atol=1e-5)
                     and torch.allclose(held(DualHoldClippedCFG, False, c, t, u, lam_text=3.0, lam_melody=6.0, clip=0.25),
                                        probs(bare(DualClippedCFG, lam_text=3.0, lam_melody=6.0, clip=0.25).guide(c, t, u)), atol=1e-4)))
    return out


class FrameProbe(Traced, MusicGenInference):
    """Records, for every sampled token, the frame it belongs to: codebook k at sequence step s holds frame s - 1 - k."""

    def generate_tokens(self, cond, n_frames):
        self._count = 0
        return super().generate_tokens(cond, n_frames)

    def guide(self, cond_logits, uncond_logits):
        self._count += 1
        k = torch.arange(K, device=cond_logits.device).view(1, K, 1)
        self.record(frame=(self._count - 1 - k).expand(cond_logits.shape[0], K, 1))
        return super().guide(cond_logits, uncond_logits)


def generation_checks(models):
    texts = ["a gentle acoustic guitar tune", "driving electronic dance track"]
    notes = (torch.randint(0, 12, (2, 1)) + torch.arange(32) // 8) % 12  # a 4 s melody: one pitch class per second
    chroma = torch.nn.functional.one_hot(notes, 12).float()  # [2, 32, 12]
    out = []

    probe = FrameProbe(models, duration=4.0)
    seed_all(0)
    probe.generate(texts, chroma=chroma)
    T = probe.traces["frame"].shape[-1]
    frames = torch.arange(T, device=probe.device).float().expand(2, K, T)
    out.append(check("traces are frame-aligned through the delay pattern", torch.equal(probe.traces["frame"], frames)))

    adaptive = methods.build("adaptive", models, wrap=traced, duration=4.0, lambda_max=5.0, tau=0.3)
    seed_all(1)
    _, tokens = adaptive.generate(texts, chroma=chroma, return_tokens=True)
    s, lam = adaptive.traces["s"], adaptive.traces["lam"]
    out.append(check(f"traces of the proposal: shape {tuple(s.shape)}, finite, s >= 0, lambda_t follows the formula "
                     f"(mean s = {s.mean():.3f} nats, mean lambda = {lam.mean():.2f})",
                     s.shape == tokens.shape and bool(torch.isfinite(s).all()) and s.min() > -1e-4
                     and torch.allclose(lam, 1 + 4.0 * (s / 0.3).clamp(0, 1), atol=1e-3)))
    seed_all(1)
    _, tokens_again = adaptive.generate(texts, chroma=chroma, return_tokens=True)
    out.append(check("same seed, same tokens (determinism)", torch.equal(tokens, tokens_again)))
    seed_all(1)
    _, tokens_plain = methods.build("adaptive", models, duration=4.0, lambda_max=5.0, tau=0.3).generate(
        texts, chroma=chroma, return_tokens=True)
    out.append(check("tracing does not change the generated tokens", torch.equal(tokens, tokens_plain)))

    # a scale given per token from outside: it must arrive at the right token, and tracing must read it back
    schedule = 1 + torch.rand(2, K, T, device=probe.device) * 3
    scheduled = traced(ScheduledCFG)(models, duration=4.0, schedule=schedule)
    seed_all(2)
    scheduled.generate(texts, chroma=chroma)
    out.append(check("a scheduled scale reaches its token and is read back from the output",
                     torch.allclose(scheduled.traces["lam"], schedule, atol=1e-3)))
    static = StaticCFG(models, duration=4.0)
    constant = ScheduledCFG(models, duration=4.0, schedule=torch.full((2, K, T), 3.0))
    seed_all(2)
    _, tokens_s = static.generate(texts, chroma=chroma, return_tokens=True)
    seed_all(2)
    _, tokens_c = constant.generate(texts, chroma=chroma, return_tokens=True)
    out.append(check("a constant schedule is static CFG (identical tokens)", torch.equal(tokens_s, tokens_c)))

    # the promotion hold reads the changes of the melody from its condition: its method files against the scheduled
    # diagnostics, whose windows are built from the chromagram outside the sampler
    from exploration import schedules
    short = (torch.randint(0, 12, (2, 1)) + torch.arange(32) // 2) % 12  # a melody of notes 256 ms long
    cases = (("hold", dict(cfg_coef=3.0, hold=0.2, share=0.0, lam_hold=0.0), "splitscheduled", dict(lam_down=3.0),
              notes, "lo=0,hi=3,pre=0.2,post=0"),
             ("hold", dict(cfg_coef=3.0, hold=0.2, share=0.4, lam_hold=0.0), "splitscheduled", dict(lam_down=3.0),
              short, "lo=0,hi=3,pre=0.2,post=0,frac=0.4"),  # the share limit binds: 0.4 * 256 ms < 0.2 s
             ("dual_hold", dict(lam_text=3.0, lam_melody=3.0, hold=0.2, share=0.0, lam_hold=0.0),
              "dualhold", dict(lam_text=3.0, lam_melody=3.0), notes, "lo=0,hi=3,pre=0.2,post=0"))
    for name, hparams, diagnostic, diagnostic_hparams, melody, source in cases:
        clips = [{"chroma": row.tolist(), "duration": 4.0} for row in melody]
        window = schedules.build({"schedule": {"kind": "cwindow", "source": source}, "seed": 0}, 0, clips)
        one_hot = torch.nn.functional.one_hot(melody, 12).float()
        seed_all(4)
        _, tokens_rule = methods.build(name, models, duration=4.0, **hparams).generate(texts, chroma=one_hot, return_tokens=True)
        seed_all(4)
        _, tokens_diag = methods.build(diagnostic, models, duration=4.0, schedule=window, **diagnostic_hparams).generate(
            texts, chroma=one_hot, return_tokens=True)
        out.append(check(f"'{name}' (share {hparams['share']:g}) finds the melody changes itself: identical tokens to "
                         f"'{diagnostic}' with given windows",
                         torch.equal(tokens_rule, tokens_diag) and bool((window < 3).any())))
    clips = [{"chroma": row.tolist(), "duration": 4.0} for row in short]
    limited, unlimited = (schedules.build({"schedule": {"kind": "cwindow", "source": source}, "seed": 0}, 0, clips)
                          for source in ("lo=0,hi=3,pre=0.2,post=0,frac=0.4", "lo=0,hi=3,pre=0.2,post=0"))
    out.append(check("the limit on the share shortens the hold of short notes",
                     bool((limited < 3).sum() < (unlimited < 3).sum())))

    # condition mixins: rows are [conditional | unconditional], the melody prefix is [2B, 235 frames, dim]
    plain = StaticCFG(models).build_conditions(texts, chroma=chroma)["self_wav"][0]
    combined = methods.build("clipped+zn+delay", models).build_conditions(texts, chroma=chroma)["self_wav"][0]
    out.append(check("zero null: unconditional melody rows are zero (upstream: a constant non-zero embedding)",
                     not bool(combined[2:].any()) and bool(plain[2:].any())))
    out.append(check("melody delay: conditional melody rows move one frame later, the first frame is held",
                     torch.equal(combined[:2, 1:], plain[:2, :-1]) and torch.equal(combined[:2, 0], plain[:2, 0])))
    late = torch.cat([chroma[:, :1], chroma[:, :-1]], dim=1)  # the delayed chromagram the evaluation runner feeds
    runner = methods.build("static+zn", models).build_conditions(texts, chroma=late)["self_wav"][0]
    out.append(check("melody delay equals feeding the delayed chromagram (over the length of the melody)",
                     torch.equal(combined[:, :chroma.shape[1]], runner[:, :chroma.shape[1]])))

    vanilla = MusicGenInference(models, duration=4.0)
    seed_all(2)
    _, tokens_v = vanilla.generate(texts, chroma=chroma, return_tokens=True)
    agree = (tokens_v == tokens_s).float().mean().item()
    print(f"INFO  StaticCFG (fp32 log-space) vs vanilla (fp16 logits), same seed: {100 * agree:.1f}% identical tokens")
    return out


def main():
    results = formula_checks() + generation_checks(load_models())
    assert all(results), "guidance checks failed"
    print("all guidance checks passed")


if __name__ == "__main__":
    main()
