"""The proposal (docs/Project_Proposal.pdf, Section 3): a guidance scale that grows with the evidence.

    log p~ = log p_u + lambda_t * d_t,                           d_t = log p_c - log p_u      (Eq. 1)
    lambda_t = 1 + (lambda_max - 1) * min(1, s_t / tau),         s_t = KL(p_c || p_u)         (Eq. 6)

Guidance is off where the two predictions agree (s_t = 0) and reaches lambda_max once s_t exceeds tau.
"""
import torch

from infer_base import MusicGenInference


class AdaptiveCFG(MusicGenInference):
    lambda_max = 3.0  # cap of the guidance scale
    tau = 1.0  # evidence (nats) at which the cap is reached: a scalar, or one value per codebook [K, 1]

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence                                    (Eq. 1)
        s = (logp_c.exp() * d).sum(dim=-1, keepdim=True)  # s_t = KL(p_c || p_u)                (Eq. 6)
        lam = 1 + (self.lambda_max - 1) * (s / self.tau).clamp(0, 1)  # lambda_t                (Section 3)
        return logp_u + lam * d  # log p~ = log p_u + lambda_t * d_t                (Eq. 1)
