"""Diagnostic: separate text and melody scales, with the melody evidence of every candidate bounded.

In its conditional form  log p~ = log p_tm + (lam_text - 1) * d_text + (lam_melody - 1) * d_melody  (infer_dual_cfg.py),
the promotion of a candidate by the melody is limited as in infer_clipped_cfg.py:

    log p~(a) = log p_tm(a) + (lam_text - 1) * d_text(a) + (lam_melody - 1) * min(d_melody(a), clip)

clip = inf is DualCFG; clip = 0 lets the melody only suppress candidates.
"""
import torch

from infer_dual_cfg import DualCFG


class DualClippedCFG(DualCFG):
    clip = 0.25  # upper bound on the melody evidence d_melody(a) of a candidate, in nats

    def guide(self, full_logits, text_logits, uncond_logits):  # each [B, K, card]
        logp_tm = torch.log_softmax(full_logits.float(), dim=-1)  # log p(a_t | a_<t, text, melody)
        logp_t = torch.log_softmax(text_logits.float(), dim=-1)  # log p(a_t | a_<t, text)
        logp_0 = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d_text, d_melody = logp_t - logp_0, logp_tm - logp_t
        return logp_tm + (self.lam_text - 1) * d_text + (self.lam_melody - 1) * d_melody.clamp(max=self.clip)
