"""Diagnostic (knock-out): guide only a chosen subset of the tokens.

Tokens in the subset get the static scale `cfg_coef`; all others are sampled from the conditional model
(lambda = 1). The subset is defined by the evidence s_t = KL(p_c || p_u) of the step -- above (`keep="high"`)
or below (`keep="low"`) `threshold` -- and by the codebook. This shows on which tokens guidance matters.
"""
import torch

from infer_base import MusicGenInference


class GatedCFG(MusicGenInference):
    threshold = 0.0  # nats; a scalar or a [K, 1] tensor (one per codebook)
    keep = "high"  # guide tokens with s_t >= threshold ("high") or with s_t < threshold ("low")
    codebooks = "0123"  # codebooks that are guided at all

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)
        d = logp_c - logp_u  # d_t
        s = (logp_c.exp() * d).sum(dim=-1, keepdim=True)  # s_t = KL(p_c || p_u)
        selected = (s >= self.threshold) if self.keep == "high" else (s < self.threshold)
        in_codebook = torch.tensor([str(k) in str(self.codebooks) for k in range(s.shape[1])], device=s.device)
        in_codebook = in_codebook.view(1, -1, 1)
        lam = torch.where(selected & in_codebook, float(self.cfg_coef), 1.0)  # lambda_t in {1, cfg_coef}
        return logp_u + lam * d  # log p~ = log p_u + lambda_t * d_t
