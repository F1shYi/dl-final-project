"""Clipped CFG: the evidence of every token is bounded before it is scaled.

Eq. (1) can be written  log p~(a) = log p_c(a) + (lambda - 1) * d_t(a),  d_t(a) = log p_c(a) - log p_u(a). Here

    log p~(a) = log p_c(a) + (lambda - 1) * min(d_t(a), clip)

Tokens the condition disfavours (d_t < 0) are suppressed with the full scale; tokens it favours are promoted by
at most (lambda - 1) * clip nats. `clip = inf` is static CFG, `clip = 0` never promotes a token. Equivalently,
each token a has its own scale, which shrinks with its evidence:

    lambda_t(a) = lambda                                        if d_t(a) <= 0
    lambda_t(a) = 1 + (lambda - 1) * min(1, clip / d_t(a))      if d_t(a) > 0
"""
import torch

from infer_base import MusicGenInference


class ClippedCFG(MusicGenInference):
    clip = 0.25  # upper bound on the evidence d_t(a) of a token, in nats

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        return logp_c + (self.cfg_coef - 1) * d.clamp(max=self.clip)  # log p~ = log p_c + (lambda - 1) min(d_t, clip)
