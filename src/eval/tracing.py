"""What did a guidance rule do at every sampled token?  (instrumentation for the evaluation)

`traced(cls)` extends any sampler class without touching its rule. During generation it measures, per token,

    s        the evidence of the step, s_t = KL(p_c || p_u)                             (from the rule's inputs)
    lam      the guidance scale the rule applied: the slope of log p~ - log p_u against the evidence d_t between
             the most favoured and the most disfavoured token                           (from the rule's output)
    ent_c    the entropy of the conditional prediction, H(p_c), in nats;  pmax_c: its largest probability
    ent      the entropy of the distribution the token is drawn from (guided, at the sampling temperature)
    d_tok, lpc_tok, lpu_tok
             of the token that was sampled: its evidence d_t(a), log p_c(a) and log p_u(a)
    s_mel, s_text
             with three branches (text + melody | text | unconditional): KL(p_tm || p_t) and KL(p_t || p_0)

For a rule with one scale per step (static, the proposal, its reverse) `lam` is that scale; for a rule with a
scale per token (clipped CFG) it is the scale across the range of the evidence. After `generate`,
`sampler.traces[name]` holds each quantity per audio frame: [B, K, T].
"""
from collections import defaultdict

import torch


def _kl(logp, logq):
    return (logp.exp() * (logp - logq)).sum(dim=-1, keepdim=True)


def _entropy(logp):
    return -(logp.exp() * logp).sum(dim=-1, keepdim=True)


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
        self.record(s=_kl(logp_c, logp_u), lam=lam, ent_c=_entropy(logp_c),
                    pmax_c=logp_c.max(dim=-1, keepdim=True).values.exp())
        if len(other_logits) == 2:  # [text + melody | text | unconditional]
            logp_t = torch.log_softmax(other_logits[0].float(), dim=-1)
            self.record(s_mel=_kl(logp_c, logp_t), s_text=_kl(logp_t, logp_u))
        self._last = (logp_c, logp_u)
        return guided

    def sample(self, logits):
        token = super().sample(logits)  # [B, K, 1]
        logp_c, logp_u = self._last
        temp = self.temp if (self.use_sampling and self.temp > 0) else 1.0
        self.record(ent=_entropy(torch.log_softmax(logits.float() / temp, dim=-1)),
                    lpc_tok=logp_c.gather(-1, token), lpu_tok=logp_u.gather(-1, token),
                    d_tok=(logp_c - logp_u).gather(-1, token))
        return token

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
