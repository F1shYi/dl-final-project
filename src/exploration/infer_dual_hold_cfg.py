"""Diagnostic: separate text and melody scales; the scale that promotes candidates for the melody is scheduled.

    log p~(a) = log p_tm(a) + (lam_text - 1) * d_text(a)
                + (lambda_t - 1) * max(d_melody(a), 0) + (lam_melody - 1) * min(d_melody(a), 0)

`schedule` [B, K, T] holds lambda_t (exploration/schedules.py). With a window schedule the melody stops promoting
candidates while it is about to change; its suppression and the text guidance stay as they are.
"""
import torch

from infer_dual_cfg import DualCFG
from exploration.infer_scheduled_cfg import ScheduledCFG


class DualHoldCFG(ScheduledCFG, DualCFG):
    def guide(self, full_logits, text_logits, uncond_logits):  # each [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_tm = torch.log_softmax(full_logits.float(), dim=-1)
        logp_t = torch.log_softmax(text_logits.float(), dim=-1)
        logp_0 = torch.log_softmax(uncond_logits.float(), dim=-1)
        d_text, d_melody = logp_t - logp_0, logp_tm - logp_t
        lam_up = self._lam[..., self._step, None]  # promotion scale of the melody, read from the schedule
        return (logp_tm + (self.lam_text - 1) * d_text
                + (lam_up - 1) * d_melody.clamp(min=0) + (self.lam_melody - 1) * d_melody.clamp(max=0))
