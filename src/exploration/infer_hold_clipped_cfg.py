"""Diagnostic: the promotion hold with the promoted evidence of every candidate bounded as well.

    log p~(a) = log p_c(a) + (lambda_t - 1) * min(max(d_t(a), 0), clip) + (lambda - 1) * min(d_t(a), 0)

lambda_t as in infer_hold_cfg.py: lam_hold while the conditioning melody is about to change, lambda everywhere else.
The promotion is limited per position by the hold and per candidate by the bound of infer_clipped_cfg.py.
clip = inf is HoldCFG; hold = 0 is clipped CFG.
"""
import torch

from infer_hold_cfg import HoldCFG


class HoldClippedCFG(HoldCFG):
    clip = 0.1  # upper bound on the promoted evidence d_t(a) of a candidate, in nats

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        lam_up = torch.where(self._held[..., self._step, None], self.lam_hold, self.cfg_coef)  # lambda_t
        return logp_c + (lam_up - 1) * d.clamp(min=0, max=self.clip) + (self.cfg_coef - 1) * d.clamp(max=0)
