"""What did a guidance rule do at every sampled token?  (instrumentation for the evaluation)

`traced(cls)` extends any sampler class without touching its rule. During generation it measures, per token,

    s     the evidence of the step, s_t = KL(p_c || p_u)                                (from the rule's inputs)
    lam   the guidance scale the rule applied: the slope of log p~ - log p_u against the evidence d_t between
          the most favoured and the most disfavoured token                              (from the rule's output)

For a rule with one scale per step (static, the proposal, its reverse) `lam` is that scale; for a rule with a
scale per token (clipped CFG) it is the scale across the range of the evidence. After `generate`,
`sampler.traces[name]` holds each quantity per audio frame: [B, K, T].
"""
from collections import defaultdict

import torch


class Traced:
    def generate_tokens(self, cond, n_frames):
        self._steps = defaultdict(list)
        codes = super().generate_tokens(cond, n_frames)
        pattern = self.lm.pattern_provider.get_pattern(n_frames)
        self.traces = {name: to_frames(pattern, torch.cat(steps, dim=-1)) for name, steps in self._steps.items()}
        return codes

    def guide(self, cond_logits, *other_logits):  # the last branch is the unconditional one
        guided = super().guide(cond_logits, *other_logits)
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)
        logp_u = torch.log_softmax(other_logits[-1].float(), dim=-1)
        d = logp_c - logp_u
        boost = guided.float() - logp_u  # = lambda * d_t (+ a constant) for a rule with one scale per step
        top, bottom = d.argmax(dim=-1, keepdim=True), d.argmin(dim=-1, keepdim=True)
        lam = (boost.gather(-1, top) - boost.gather(-1, bottom)) / (d.gather(-1, top) - d.gather(-1, bottom))
        self.record(s=(logp_c.exp() * d).sum(dim=-1, keepdim=True), lam=lam)
        return guided

    def record(self, **tensors):
        """Log per-step tensors [B, K, 1]; after generation `self.traces[name]` is [B, K, T]."""
        for name, x in tensors.items():
            self._steps[name].append(x.detach().float().expand(-1, self.lm.num_codebooks, -1))


def traced(cls):
    return type("Traced" + cls.__name__, (Traced, cls), {})


def to_frames(pattern, steps):
    """[B, K, S-1] (one column per sampled sequence step) -> [B, K, T] (one column per audio frame)."""
    nan = torch.full_like(steps[..., :1], float("nan"))  # step 0 is never sampled
    return pattern.revert_pattern_sequence(torch.cat([nan, steps], dim=-1), special_token=float("nan"))[0]
