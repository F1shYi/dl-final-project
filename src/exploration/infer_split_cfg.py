"""Diagnostic: separate constant scales for the candidates the condition favours and those it disfavours.

Eq. (1) is  log p~(a) = log p_c(a) + (lambda - 1) * d_t(a). Here the scale depends on the sign of the evidence:

    log p~(a) = log p_c(a) + (lam_up - 1) * max(d_t(a), 0) + (lam_down - 1) * min(d_t(a), 0)

lam_up = lam_down is static CFG; lam_up = 1 only suppresses (clipped CFG with clip = 0); lam_down = 1 only promotes.
"""
import torch

from infer_base import MusicGenInference


class SplitCFG(MusicGenInference):
    lam_up = 3.0  # scale of the candidates with d_t(a) > 0 (promotion)
    lam_down = 3.0  # scale of the candidates with d_t(a) < 0 (suppression)

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        return logp_c + (self.lam_up - 1) * d.clamp(min=0) + (self.lam_down - 1) * d.clamp(max=0)
