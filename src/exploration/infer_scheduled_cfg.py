"""Diagnostic (controls): CFG with a guidance scale given from outside for every token.

`schedule` is a tensor [B, K, T]: the scale used when the token of codebook k at frame t is sampled. It carries
the schedules built in exploration/schedules.py -- the scales of another run shuffled over time, averaged, or
placed around the note changes of the melody -- which keep the amount of guidance but change where it is applied.
"""
import torch

from infer_base import MusicGenInference


class ScheduledCFG(MusicGenInference):
    schedule = None  # [B, K, T] guidance scale per token, frame-aligned

    def generate_tokens(self, cond, n_frames):
        pattern = self.lm.pattern_provider.get_pattern(n_frames)  # frames -> sequence steps (delay pattern)
        self._lam = pattern.build_pattern_sequence(self.schedule.to(self.device).float(), 1.0)[0]  # [B, K, S]
        self._step = 0
        return super().generate_tokens(cond, n_frames)

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)
        d = logp_c - logp_u  # d_t
        lam = self._lam[..., self._step, None]  # lambda_t read from the schedule
        return logp_u + lam * d  # log p~ = log p_u + lambda_t * d_t
