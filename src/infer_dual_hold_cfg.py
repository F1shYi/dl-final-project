"""Promotion hold on the melody, with separate text and melody scales.

    log p~(a) = log p_tm(a) + (lam_text - 1) * d_text(a)
                + (lambda_t - 1) * max(d_melody(a), 0) + (lam_melody - 1) * min(d_melody(a), 0)

d_text and d_melody as in infer_dual_cfg.py (three branches); lambda_t = lam_hold while the conditioning melody
changes pitch class within the next `hold` seconds and lam_melody everywhere else, as in infer_hold_cfg.py. The
text guidance is not touched by the hold.
"""
import torch

from infer_dual_cfg import DualCFG
from infer_hold_cfg import HoldCFG


class DualHoldCFG(HoldCFG, DualCFG):
    def guide(self, full_logits, text_logits, uncond_logits):  # each [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_tm = torch.log_softmax(full_logits.float(), dim=-1)  # log p(a_t | a_<t, text, melody)
        logp_t = torch.log_softmax(text_logits.float(), dim=-1)  # log p(a_t | a_<t, text)
        logp_0 = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d_text, d_melody = logp_t - logp_0, logp_tm - logp_t
        lam_up = torch.where(self._held[..., self._step, None], self.lam_hold, self.lam_melody)  # lambda_t
        return (logp_tm + (self.lam_text - 1) * d_text
                + (lam_up - 1) * d_melody.clamp(min=0) + (self.lam_melody - 1) * d_melody.clamp(max=0))
