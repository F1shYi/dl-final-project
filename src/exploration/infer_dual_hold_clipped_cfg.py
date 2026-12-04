"""Diagnostic: separate text and melody scales, promotion hold on the melody, promoted melody evidence bounded.

    log p~(a) = log p_tm(a) + (lam_text - 1) * d_text(a)
                + (lambda_t - 1) * min(max(d_melody(a), 0), clip) + (lam_melody - 1) * min(d_melody(a), 0)

infer_dual_hold_cfg.py with the bound of infer_dual_clipped_cfg.py on the promoted melody evidence. clip = inf is
DualHoldCFG; hold = 0 is DualClippedCFG.
"""
import torch

from infer_dual_hold_cfg import DualHoldCFG


class DualHoldClippedCFG(DualHoldCFG):
    clip = 0.25  # upper bound on the promoted melody evidence d_melody(a) of a candidate, in nats

    def guide(self, full_logits, text_logits, uncond_logits):  # each [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_tm = torch.log_softmax(full_logits.float(), dim=-1)  # log p(a_t | a_<t, text, melody)
        logp_t = torch.log_softmax(text_logits.float(), dim=-1)  # log p(a_t | a_<t, text)
        logp_0 = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d_text, d_melody = logp_t - logp_0, logp_tm - logp_t
        lam_up = torch.where(self._held[..., self._step, None], self.lam_hold, self.lam_melody)  # lambda_t
        return (logp_tm + (self.lam_text - 1) * d_text
                + (lam_up - 1) * d_melody.clamp(min=0, max=self.clip) + (self.lam_melody - 1) * d_melody.clamp(max=0))
