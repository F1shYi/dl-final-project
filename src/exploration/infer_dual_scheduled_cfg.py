"""Diagnostic: separate text and melody scales, the melody scale given from outside for every token.

    log p~ = log p_0 + lam_text * d_text + lambda_t * d_melody

`schedule` [B, K, T] holds lambda_t (see exploration/schedules.py: windows around the changes of the conditioning
melody, random windows); the text scale stays constant.
"""
import torch

from infer_dual_cfg import DualCFG
from exploration.infer_scheduled_cfg import ScheduledCFG


class DualScheduledCFG(ScheduledCFG, DualCFG):
    def guide(self, full_logits, text_logits, uncond_logits):  # each [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_tm = torch.log_softmax(full_logits.float(), dim=-1)
        logp_t = torch.log_softmax(text_logits.float(), dim=-1)
        logp_0 = torch.log_softmax(uncond_logits.float(), dim=-1)
        lam = self._lam[..., self._step, None]  # lambda_t of the melody, read from the schedule
        return logp_0 + self.lam_text * (logp_t - logp_0) + lam * (logp_tm - logp_t)
