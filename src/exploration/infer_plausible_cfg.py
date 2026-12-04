"""Diagnostic: guidance only on the candidates the conditional model itself finds plausible.

    log p~(a) = log p_c(a) + (lambda - 1) * d_t(a)     if p_c(a) >= alpha * max_a' p_c(a')
    log p~(a) = log p_c(a)                             otherwise

The evidence of an implausible candidate is the difference of two extrapolated log-probabilities (the "tail
noise" of the proposal); it is not scaled. alpha = 0 is static CFG.
"""
import math

import torch

from infer_base import MusicGenInference


class PlausibleCFG(MusicGenInference):
    alpha = 0.01  # a candidate is plausible if its conditional probability is at least alpha times the largest

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        threshold = logp_c.max(dim=-1, keepdim=True).values + (math.log(self.alpha) if self.alpha > 0 else -math.inf)
        return logp_c + (self.cfg_coef - 1) * d * (logp_c >= threshold)
