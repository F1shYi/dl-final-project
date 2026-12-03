# 00 — What does the evidence look like? (diagnostics before any guidance sweep)

**Question.** The proposal rests on three statements about the evidence `d_t = log p_c − log p_u`:
it is large at note onsets, small during held notes, and otherwise "tail noise" on tokens both models
find nearly impossible. Are they true for MusicGen-melody, and what is `p_u` in the first place?

**Code.** `src/eval/evidence_analysis.py` (`teacher` and `onsets` commands), `src/eval/timing_analysis.py`.
**Data.** `teacher`: 261 real 10 s excerpts from Song Describer with their own caption and chromagram,
fed teacher-forced. `onsets`: traces of `s_t` recorded while generating the 50 exploration songs.
All numbers are per codebook 0…3 unless stated; `s_t = KL(p_c ‖ p_u)` in nats.

## 1. The unconditional branch of the public API is not the one the model was trained with

Through `MusicGen.get_pretrained` + `generate_with_chroma`, the unconditional rows receive a
chromagram that is one-hot on pitch class **C** in all 235 frames (the arg-max of an all-zero chroma, with
masking switched off). In training a dropped melody was a masked, all-zero prefix. Three candidates:

| unconditional branch | melody prefix | text prefix |
|---|---|---|
| **N1** public API (vanilla) | one-hot C × 235 | zeros × L |
| **N2** zero null | zeros × 235 | zeros × L |
| **N3** training structure | zeros × 5 | zeros × 1 |

Negative log-likelihood of real music tokens (nats per token, lower = better model of the data):

| branch | cb 0 | cb 1 | cb 2 | cb 3 | mean |
|---|---|---|---|---|---|
| text + melody | 3.150 | 3.848 | 4.146 | 4.375 | 3.880 |
| unconditional, N1 | 3.239 | 3.902 | 4.166 | 4.385 | 3.923 |
| unconditional, N2 | 3.197 | 3.874 | 4.152 | 4.375 | 3.899 |
| unconditional, N3 | 3.198 | 3.875 | 4.152 | 4.375 | 3.900 |

N1 is a worse model of unconditional music than N2/N3 by 0.023 nats per token — about half of
everything the melody condition buys (0.043). N2 equals N3, so the fix needs no second forward pass:
zero the melody rows of the unconditional branch (`src/infer_zero_null_cfg.py`, method suffix `+zn`).

## 2. The evidence is small, mostly about the melody, and unequal across codebooks

| mean KL (nats), N1 | cb 0 | cb 1 | cb 2 | cb 3 |
|---|---|---|---|---|
| joint, `KL(p_text+melody ‖ p_null)` — the proposal's `s_t` | 0.172 | 0.106 | 0.059 | 0.042 |
| melody part, `KL(p_text+melody ‖ p_text)` | 0.159 | 0.096 | 0.050 | 0.034 |
| text part, `KL(p_text ‖ p_null)` | 0.019 | 0.014 | 0.012 | 0.011 |

About 90 % of the evidence is melody evidence. Codebook 0 carries four times the evidence of codebook 3,
so a single threshold τ for all codebooks would mostly be a per-codebook schedule; thresholds are
therefore set per codebook. During generation with static λ = 3 the quantiles of `s_t` are (N1):
median 0.025 / 0.019 / 0.014 / 0.012, 90th percentile 0.19 / 0.10 / 0.05 / 0.036, 99th percentile
0.88 / 0.42 / 0.18 / 0.11.

## 3. A constant scale already concentrates on the high-evidence tokens

For static CFG the distance between the sampled distribution and the conditional one is
`KL(p_c ‖ p~_λ) = (λ−1)(D_λ − D_1) ≈ (λ−1)²·s_t`. Measured at λ = 3 (N1), the low-evidence half of the
tokens contributes only 4 % / 7 % / 17 % / 28 % of this perturbation. Switching guidance off on
low-evidence tokens — what the proposal does — therefore changes little for the coarse codebooks.

## 4. Tail noise exists, and it sits on the high-evidence tokens

Probability that a sampled token (after top-250) is one that *both* models gave less than 10⁻⁴:

| λ | cb 0 | cb 1 | cb 2 | cb 3 | of which on the low-evidence half (cb 0) | cb 0 with the evidence clipped at 0 |
|---|---|---|---|---|---|---|
| 3 | 1.7 % | 0.9 % | 0.5 % | 0.3 % | 20 % | 0.20 % |
| 5 | 6.5 % | 3.6 % | 2.2 % | 1.4 % | 27 % | 0.23 % |
| 8 | 14.8 % | 9.5 % | 6.4 % | 4.9 % | 33 % | 0.26 % |

The premise holds at high λ. Two thirds to four fifths of this mass is on high-evidence tokens, where a scale
proportional to the evidence applies its full strength; bounding the evidence of each token instead
(`05_anticipation_fixes.md`, clipped CFG) keeps it at 0.2 % whatever the scale. The Rényi ratio
`D_3 / (3·D_1)` is 1.30 / 1.21 / 1.17 / 1.08 (1 for a Gaussian log-ratio): mildly heavy-tailed.

## 5. The evidence does lock to melody changes — and also to the start of the clip

![evidence](../figures/pop909_explore_evidence.png)

- Mean evidence of codebook 0 falls from 0.42 nats in the first second to 0.10 in the tenth
  (teacher-forced). Any evidence-driven scale is partly a "more guidance at the start" schedule.
- Around changes of the target pitch class the evidence rises. Generating without guidance (λ = 1), the
  mean within 120 ms after a change is 2.9× the mean elsewhere for codebook 0 (2.3× / 1.9× / 1.6× for
  codebooks 1–3; a shuffled event train gives ≤ 1.19×), AUROC 0.69 for telling the two sets apart.
- With guidance the peak moves about 180 ms *before* the target change (ratio 1.9, AUROC 0.66 at
  λ = 3). The next page explains why: guided generation plays the melody early.

## Verdict

| premise of the proposal | what the measurements show |
|---|---|
| evidence spikes at note onsets, drops during held notes | **yes, moderately**: ×1.6–2.9 on average, AUROC 0.61–0.69; the position in the clip has a larger effect |
| tail noise is amplified by a constant λ | **yes, at high λ** (1.7 % of codebook-0 samples at λ = 3, 15 % at λ = 8) |
| the tail noise sits on low-evidence steps, so scaling by evidence removes it | **here most of it sits on high-evidence tokens**; bounding the evidence per token is what removes it |
| `p_u` is the unconditional model | **through the public API it is a constant-C melody**, a measurably worse model; zeroing the melody rows restores the trained one |

Reproduce: `src/scripts/exploration/00_evidence_diagnostics.sh`, i.e. `python -I -m eval.evidence_analysis teacher --clips 256`, then
`python -I -m eval.evidence_analysis onsets outputs/runs/pop909_explore/static/cfg_coef=1/seed0 …`.
