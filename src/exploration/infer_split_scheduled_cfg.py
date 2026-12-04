"""Diagnostic: the promotion scale given from outside for every token, the suppression scale constant.

    log p~(a) = log p_c(a) + (lambda_t - 1) * max(d_t(a), 0) + (lam_down - 1) * min(d_t(a), 0)

`schedule` [B, K, T] holds lambda_t (exploration/schedules.py). With a window schedule, the candidates the
condition favours are not promoted while the melody is about to change, and the candidates it disfavours stay
suppressed everywhere.
"""
import torch

from exploration.infer_scheduled_cfg import ScheduledCFG
from exploration.infer_split_cfg import SplitCFG


class SplitScheduledCFG(ScheduledCFG, SplitCFG):
    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)
        d = logp_c - logp_u  # d_t
        lam_up = self._lam[..., self._step, None]  # promotion scale read from the schedule
        return logp_c + (lam_up - 1) * d.clamp(min=0) + (self.lam_down - 1) * d.clamp(max=0)
