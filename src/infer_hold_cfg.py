"""Promotion hold: classifier-free guidance with a scale that is local in time.

Eq. (1) can be written  log p~(a) = log p_c(a) + (lambda - 1) * d_t(a),  d_t(a) = log p_c(a) - log p_u(a):
guidance promotes the candidates the condition favours (d_t > 0) and suppresses those it disfavours (d_t < 0).
Here the promotion gets its own scale, and that scale depends on the position:

    log p~(a) = log p_c(a) + (lambda_t - 1) * max(d_t(a), 0) + (lambda - 1) * min(d_t(a), 0)

    lambda_t = lam_hold    if the conditioning melody changes pitch class within the next `hold` seconds
    lambda_t = lambda      everywhere else

Promoting the next note before it is due is what makes a guided melody arrive early. The promotion is held back
exactly there; the suppression, and with it the rest of what guidance does, stays on at every position. The hold
covers at most `share` of the note that ends at the change, so that short notes keep some promotion.
lam_hold = lambda is static CFG. The changes are read from the melody condition itself, so any melody input works.
"""
import torch

from infer_base import MusicGenInference


class HoldCFG(MusicGenInference):
    hold = 0.2  # seconds before a change of the melody during which the promotion is held back
    share = 0.5  # the hold covers at most this share of the note that ends at the change (0: no limit)
    lam_hold = 0.0  # promotion scale during the hold (1: no promotion beyond p_c; 0: favoured candidates fall back to p_u)

    def generate_tokens(self, cond, n_frames):
        melody = cond["self_wav"][0]  # [rows, T_c, dim]: one embedding per frame of the melody, conditional rows first
        melody = melody[:melody.shape[0] // self.n_branches].float()
        extractor = self.lm.condition_provider.conditioners["self_wav"].chroma
        changed = (melody[:, 1:] != melody[:, :-1]).any(dim=-1)  # [B, T_c - 1]: the melody changes between two frames
        # Integer time in units of 1 / (2 * sample_rate * frame_rate) s. The change between melody frames f and f + 1
        # lies at (f + 0.5) * winhop / sample_rate; audio frame k starts at k / frame_rate.
        rate, unit = int(self.frame_rate), 2 * extractor.sample_rate
        change = (2 * torch.arange(changed.shape[1], device=self.device) + 1) * extractor.winhop * rate  # [T_c - 1]
        frame = (torch.arange(n_frames, device=self.device) * unit)[:, None]  # [T, 1]
        changed = changed & (change < n_frames * unit)  # changes after the end of the clip do not count
        reach = torch.full_like(changed, round(self.hold * unit * rate), dtype=torch.long)  # length of the hold [B, T_c - 1]
        if self.share > 0:  # ... limited to a share of the note between the previous change and this one
            previous = torch.cummax(torch.where(changed, change, 0), dim=1).values
            previous = torch.cat([torch.zeros_like(previous[:, :1]), previous[:, :-1]], dim=1)
            reach = torch.minimum(reach, ((change - previous).double() * self.share).long())
        ahead = (frame >= (change - reach)[:, None, :]) & (frame < change)  # [B, T, T_c - 1]: the change is ahead
        held = (changed[:, None, :] & ahead).any(dim=-1)  # [B, T]: the promotion is held at this frame
        held = held[:, None, :].repeat(1, self.lm.num_codebooks, 1).float()
        pattern = self.lm.pattern_provider.get_pattern(n_frames)  # frames -> sequence steps (delay pattern)
        self._held = pattern.build_pattern_sequence(held, 0.0)[0] > 0.5  # [B, K, S]
        self._step = 0
        return super().generate_tokens(cond, n_frames)

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        lam_up = torch.where(self._held[..., self._step, None], self.lam_hold, self.cfg_coef)  # lambda_t
        return logp_c + (lam_up - 1) * d.clamp(min=0) + (self.cfg_coef - 1) * d.clamp(max=0)
