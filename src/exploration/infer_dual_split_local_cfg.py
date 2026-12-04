"""Diagnostic: separate text and melody scales; the melody's promotion scale follows its evidence at the step.

    log p~(a) = log p_tm(a) + (lam_text - 1) * d_text(a)
                + (lambda_t - 1) * max(d_melody(a), 0) + (lam_melody - 1) * min(d_melody(a), 0)
    lambda_t = lam_lo + (lam_hi - lam_lo) * clip((s_t - lo) / (hi - lo), 0, 1),      s_t = KL(p_tm || p_t)

lam_lo = lam_hi gives constant, separate promotion and suppression scales for the melody.
"""
import torch

from infer_dual_cfg import DualCFG


class DualSplitLocalCFG(DualCFG):
    lo, hi = 0.0, 1.0  # the range of s_t mapped onto [lam_lo, lam_hi]: scalars, or one value per codebook [K, 1]
    lam_lo, lam_hi = 3.0, 1.0  # the melody's promotion scale where its evidence is low / high

    def guide(self, full_logits, text_logits, uncond_logits):  # each [B, K, card]
        logp_tm = torch.log_softmax(full_logits.float(), dim=-1)
        logp_t = torch.log_softmax(text_logits.float(), dim=-1)
        logp_0 = torch.log_softmax(uncond_logits.float(), dim=-1)
        d_text, d_melody = logp_t - logp_0, logp_tm - logp_t
        s = (logp_tm.exp() * d_melody).sum(dim=-1, keepdim=True)  # KL(p_tm || p_t)
        lam_up = self.lam_lo + (self.lam_hi - self.lam_lo) * ((s - self.lo) / (self.hi - self.lo)).clamp(0, 1)
        return (logp_tm + (self.lam_text - 1) * d_text
                + (lam_up - 1) * d_melody.clamp(min=0) + (self.lam_melody - 1) * d_melody.clamp(max=0))
