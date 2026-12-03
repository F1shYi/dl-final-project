"""Static classifier-free guidance: Eq. (1) with a constant scale, the baseline of every comparison.

    log p~ = log p_u + lambda * d_t,        d_t = log p_c - log p_u

The same rule as `MusicGenInference.guide`, evaluated in float32 log-probabilities like the other methods, so
that a comparison with them differs in the rule and in nothing else.
"""
import torch

from infer_base import MusicGenInference


class StaticCFG(MusicGenInference):
    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        return logp_u + self.cfg_coef * d  # log p~ = log p_u + lambda * d_t        (Eq. 1)
