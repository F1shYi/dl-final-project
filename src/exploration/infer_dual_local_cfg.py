"""Diagnostic: separate text and melody scales, one of them set per position by a local signal.

    log p~ = log p_0 + lam_text * d_text + lam_melody * d_melody
    d_text = log p_t - log p_0,   d_melody = log p_tm - log p_t        (three branches, see infer_dual_cfg.py)

The scale of `term` ("melody" or "text") follows a local signal x_t in either direction, the other one stays constant:

    lambda_t = lam_lo + (lam_hi - lam_lo) * clip((x_t - lo) / (hi - lo), 0, 1)

    signal = "evidence"     x_t = KL of the term: KL(p_tm || p_t) for the melody, KL(p_t || p_0) for the text
    signal = "entropy"      x_t = H(p_tm), the uncertainty of the fully conditioned prediction
    signal = "confidence"   x_t = max_a p_tm(a)

lam_lo = lam_hi recovers DualCFG.
"""
import torch

from infer_dual_cfg import DualCFG


class DualLocalCFG(DualCFG):
    term = "melody"  # which scale is local; the other one is the constant lam_text / lam_melody
    signal = "evidence"
    lo, hi = 0.0, 1.0  # the signal range mapped onto [lam_lo, lam_hi]: scalars, or one value per codebook [K, 1]
    lam_lo, lam_hi = 1.0, 3.0  # the local scale where the signal is low / high

    def guide(self, full_logits, text_logits, uncond_logits):  # each [B, K, card]
        logp_tm = torch.log_softmax(full_logits.float(), dim=-1)  # log p(a_t | a_<t, text, melody)
        logp_t = torch.log_softmax(text_logits.float(), dim=-1)  # log p(a_t | a_<t, text)
        logp_0 = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d_text, d_melody = logp_t - logp_0, logp_tm - logp_t
        if self.signal == "evidence":
            x = ((logp_tm.exp() * d_melody) if self.term == "melody" else (logp_t.exp() * d_text)).sum(dim=-1, keepdim=True)
        elif self.signal == "entropy":
            x = -(logp_tm.exp() * logp_tm).sum(dim=-1, keepdim=True)
        else:
            x = logp_tm.max(dim=-1, keepdim=True).values.exp()
        width = torch.as_tensor(self.hi - self.lo, device=x.device, dtype=x.dtype)
        ramp = torch.where(width > 0, ((x - self.lo) / width.clamp_min(1e-12)).clamp(0, 1), (x >= self.lo).to(x.dtype))
        lam = self.lam_lo + (self.lam_hi - self.lam_lo) * ramp  # lambda_t of the local term
        lam_text, lam_melody = (self.lam_text, lam) if self.term == "melody" else (lam, self.lam_melody)
        return logp_0 + lam_text * d_text + lam_melody * d_melody
