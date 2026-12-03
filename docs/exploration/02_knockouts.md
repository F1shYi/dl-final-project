# 02 — Knock-outs: on which tokens does guidance matter?

**Question.** The proposal keeps guidance on high-evidence tokens and removes it from low-evidence ones.
Which of the two groups carries the effects of static CFG seen in `01_static_cfg.md` — the gain in note
accuracy and quality, and the early melody?

**Code.** `src/exploration/infer_gated_cfg.py`: tokens in a chosen subset get the static scale λ, all others are sampled
from the conditional model (λ = 1). The subset is "evidence `s_t` above / below a threshold" (thresholds at
per-codebook quantiles of `s_t` under static λ = 3) or "codebook 0 only / codebooks 1–3 only".
Run: `src/scripts/exploration/02_knockouts.sh`. 50 exploration songs, one seed.

## Results (zero null, λ = 3)

| guided tokens | mean λ | adherence, frame-exact | adherence, ±128 ms | melody timing | note accuracy, shift removed | FAD | production quality |
|---|---|---|---|---|---|---|---|
| none (static λ = 1) | 1.00 | 0.877 | 0.956 | −80 ms | 0.665 | 2.73 | 7.46 |
| **only the top 10 % by evidence** | 1.25 | 0.788 | 0.959 | −190 ms | 0.772 | 3.35 | 7.58 |
| only the top 25 % | 1.54 | 0.800 | 0.970 | −190 ms | 0.776 | 3.26 | 7.59 |
| only the top 50 % | 2.02 | 0.795 | 0.968 | −190 ms | 0.792 | 3.33 | 7.67 |
| all (static λ = 3) | 3.00 | 0.797 | 0.968 | −190 ms | 0.782 | 3.02 | 7.78 |
| only the bottom 50 % | 1.62 | 0.881 | 0.962 | −80 ms | 0.676 | 2.56 | 7.54 |
| **only the bottom 75 %** | 2.16 | 0.883 | 0.979 | −100 ms | 0.724 | 2.59 | 7.57 |
| only the bottom 90 % | 2.68 | 0.848 | 0.983 | −150 ms | 0.748 | 2.73 | 7.70 |

The same pattern holds at λ = 6 and with the unconditional branch as released.

## Reading

1. **The top 10 % of tokens by evidence reproduce static CFG.** Guiding them alone (mean scale 1.25)
   gives the same adherence, the same 190 ms anticipation and the same note accuracy as guiding
   everything (differences to static λ = 3: adherence −0.008, CI −0.020 … +0.004; note accuracy −0.010,
   CI −0.045 … +0.025). This is the numerical form of "a constant scale already concentrates on the
   high-evidence tokens", and it predicts that the proposal — a soft version of this gate — behaves
   like static CFG with a smaller average scale (tested in `04_adaptive_cfg.md`).
2. **Guiding the low-evidence half does nothing** (timing, adherence and FAD of λ = 1).
3. **Guidance on everything except the highest-evidence tokens is the interesting regime.** Guiding the
   bottom 75 % keeps the frame-exact adherence of no guidance (0.883 vs 0.877) and still improves the
   tolerant adherence (+0.023, CI +0.009 … +0.040) and the note accuracy (+0.060, CI +0.029 … +0.091).
   Against the best-FAD static point (λ = 1.5) it has +2.9 points of frame-exact adherence
   (CI +0.3 … +5.2) at statistically indistinguishable FAD, quality score and text match.
4. **Codebooks.** Guiding only codebook 0, or only codebooks 1–3, each reproduces most of the
   anticipation (−180 / −170 ms at λ = 3), so the early start is not a property of one codebook.

## Verdict

The high-evidence tokens are where static guidance does both its good (right notes) and its harm
(early notes, FAD). A scale that *grows* with the evidence, as proposed, keeps exactly these tokens at
full strength. The useful direction is the opposite one: hold guidance back where the evidence is high.
This motivates the evidence-capped, clipped and melody-aware variants in the following pages.
