"""Evidence-capped guidance: the proposal's rule with its direction reversed.

    log p~ = log p_u + lambda_t * d_t,                                d_t = log p_c - log p_u
    lambda_t = lambda_max - (lambda_max - 1) * min(1, s_t / tau),     s_t = KL(p_c || p_u)

Full guidance where the two predictions agree, none (lambda_t = 1) once the evidence s_t of the step reaches tau.
"""
import torch

from infer_base import MusicGenInference


class CappedCFG(MusicGenInference):
    lambda_max = 3.0  # guidance scale where there is no evidence
    tau = 0.1  # evidence (nats) at which guidance is off: a scalar, or one value per codebook [K, 1]

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        s = (logp_c.exp() * d).sum(dim=-1, keepdim=True)  # s_t = KL(p_c || p_u)
        lam = self.lambda_max - (self.lambda_max - 1) * (s / self.tau).clamp(0, 1)  # lambda_t
        return logp_u + lam * d  # log p~ = log p_u + lambda_t * d_t
