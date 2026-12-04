"""Diagnostic: a guidance scale per position, set by a local signal, in either direction.

    log p~ = log p_u + lambda_t * d_t,        lambda_t = lam_lo + (lam_hi - lam_lo) * ramp(x_t)
    ramp(x) = clip((x - lo) / (hi - lo), 0, 1)                      (a hard gate at `lo` when hi == lo)

`x_t` is computed at the step, from the two predictions CFG already makes:

    signal = "evidence"     x_t = KL(p_c || p_u), how much the condition changes the prediction
    signal = "entropy"      x_t = H(p_c), how uncertain the conditional model is (nats)
    signal = "confidence"   x_t = max_a p_c(a)

lam_lo < lam_hi amplifies guidance where the signal is high, lam_lo > lam_hi suppresses it there. With
signal = "evidence", lo = 0, hi = tau: (lam_lo, lam_hi) = (1, lambda_max) is the proposal's rule
(infer_adaptive_cfg.py) and (lambda_max, 1) its reverse (exploration/infer_capped_cfg.py).
"""
import torch

from infer_base import MusicGenInference


class LocalCFG(MusicGenInference):
    signal = "evidence"
    lo, hi = 0.0, 1.0  # the signal range mapped onto [lam_lo, lam_hi]: scalars, or one value per codebook [K, 1]
    lam_lo, lam_hi = 1.0, 3.0  # the scale where the signal is low / high

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        if self.signal == "evidence":
            x = (logp_c.exp() * d).sum(dim=-1, keepdim=True)  # KL(p_c || p_u)
        elif self.signal == "entropy":
            x = -(logp_c.exp() * logp_c).sum(dim=-1, keepdim=True)  # H(p_c)
        else:
            x = logp_c.max(dim=-1, keepdim=True).values.exp()  # max p_c
        width = torch.as_tensor(self.hi - self.lo, device=x.device, dtype=x.dtype)
        ramp = torch.where(width > 0, ((x - self.lo) / width.clamp_min(1e-12)).clamp(0, 1), (x >= self.lo).to(x.dtype))
        lam = self.lam_lo + (self.lam_hi - self.lam_lo) * ramp  # lambda_t
        return logp_u + lam * d  # log p~ = log p_u + lambda_t * d_t
