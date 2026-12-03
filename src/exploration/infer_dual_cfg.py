"""Diagnostic: separate guidance scales for the text and for the melody (three CFG branches).

Vanilla CFG drops text and melody together, so one scale amplifies both kinds of evidence. Here the evidence
is split with a third, text-only branch:

    log p~ = log p_0 + lam_text * (log p_t - log p_0) + lam_melody * (log p_tm - log p_t)

p_tm: text + melody,  p_t: text only,  p_0: unconditional.  lam_text = lam_melody = lambda recovers Eq. (1).
The text-only branch takes the melody rows of the unconditional branch, so combine it with the zero null
(method "dual+zn"), where a dropped melody is the zero prefix the model was trained with.
"""
import torch

from infer_base import MusicGenInference


class DualCFG(MusicGenInference):
    n_branches = 3  # rows [text + melody | text only | unconditional]
    lam_text = 3.0  # scale of the text evidence      d_text   = log p_t  - log p_0
    lam_melody = 3.0  # scale of the melody evidence  d_melody = log p_tm - log p_t

    def build_conditions(self, texts, melody_wavs=None, melody_sr=None, chroma=None):
        cond = super().build_conditions(texts, melody_wavs, melody_sr, chroma)  # rows [text + melody | unconditional]
        B = len(texts)
        cond_rows, null_rows = torch.arange(B), torch.arange(B, 2 * B)
        text_rows = torch.cat([cond_rows, cond_rows, null_rows])  # which text each of the 3B rows uses
        melody_rows = torch.cat([cond_rows, null_rows, null_rows])  # which melody each of the 3B rows uses
        return {"description": tuple(x[text_rows] for x in cond["description"]),
                "self_wav": tuple(x[melody_rows] for x in cond["self_wav"])}

    def guide(self, full_logits, text_logits, uncond_logits):  # each [B, K, card]
        logp_tm = torch.log_softmax(full_logits.float(), dim=-1)  # log p(a_t | a_<t, text, melody)
        logp_t = torch.log_softmax(text_logits.float(), dim=-1)  # log p(a_t | a_<t, text)
        logp_0 = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d_text, d_melody = logp_t - logp_0, logp_tm - logp_t
        return logp_0 + self.lam_text * d_text + self.lam_melody * d_melody
