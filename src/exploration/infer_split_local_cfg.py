"""Diagnostic: the promotion scale follows the evidence of the step, the suppression scale is constant.

    log p~(a) = log p_c(a) + (lambda_t - 1) * max(d_t(a), 0) + (lam_down - 1) * min(d_t(a), 0)
    lambda_t = lam_lo + (lam_hi - lam_lo) * clip((s_t - lo) / (hi - lo), 0, 1),        s_t = KL(p_c || p_u)

lam_lo > lam_hi: candidates are promoted less at the steps where the condition changes the prediction most.
"""
import torch

from exploration.infer_split_cfg import SplitCFG


class SplitLocalCFG(SplitCFG):
    lo, hi = 0.0, 1.0  # the range of s_t mapped onto [lam_lo, lam_hi]: scalars, or one value per codebook [K, 1]
    lam_lo, lam_hi = 3.0, 1.0  # the promotion scale where the step evidence is low / high

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)
        d = logp_c - logp_u  # d_t
        s = (logp_c.exp() * d).sum(dim=-1, keepdim=True)  # s_t = KL(p_c || p_u)
        lam_up = self.lam_lo + (self.lam_hi - self.lam_lo) * ((s - self.lo) / (self.hi - self.lo)).clamp(0, 1)
        return logp_c + (lam_up - 1) * d.clamp(min=0) + (self.lam_down - 1) * d.clamp(max=0)
