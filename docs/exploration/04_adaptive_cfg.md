# 04 — The proposal: a guidance scale that grows with the evidence

**Hypothesis (proposal §3).** Replace the constant λ of Eq. (1) by

```
λ_t = 1 + (λ_max − 1) · min(1, s_t / τ),        s_t = KL( p(· | a_<t, c) ‖ p(· | a_<t) )
```

so that guidance is strong where the melody carries evidence (note onsets) and switched off where it does
not (held notes, tail noise). Expected: better melody adherence at equal audio quality than any static λ.

**Code.** `src/infer_adaptive_cfg.py` — one overridden method, eight lines that transcribe the formulas.
`tau` is a scalar (the literal reading) or one value per codebook. Run: `src/scripts/exploration/04_adaptive_cfg.sh`.
**Setup.** 50 exploration songs, one seed. τ is fixed in nats at quantiles of `s_t` measured under static
λ = 3: the 75th and 95th percentile per codebook, plus one run with a single τ for all codebooks.

## Results

Each row is compared with the static scale it behaves like (paired differences, 95 % CI):

| proposal | mean λ_t | static partner | Δ adherence (frame-exact) | melody timing | Δ note accuracy (shift removed) | Δ FAD | Δ text match |
|---|---|---|---|---|---|---|---|
| λ_max = 3, τ = q75 per codebook | 2.14 | λ = 3 | +0.005 (−0.004 … +0.014) | −190 vs −190 ms | +0.006 (−0.016 … +0.027) | −0.33 (−0.61 … −0.00) | +0.003 (−0.011 … +0.017) |
| λ_max = 3, τ = q95 per codebook | 1.57 | λ = 2 | +0.003 (−0.010 … +0.015) | −170 vs −170 ms | +0.006 (−0.032 … +0.042) | −0.10 (−0.61 … +0.34) | −0.004 (−0.020 … +0.013) |
| λ_max = 3, τ = 0.084 shared (literal) | 1.67 | λ = 3 | −0.002 (−0.011 … +0.009) | −190 vs −190 ms | −0.009 (−0.027 … +0.008) | −0.24 (−0.60 … +0.16) | −0.001 (−0.017 … +0.014) |
| λ_max = 6, τ = q75 per codebook | 3.61 | λ = 6 | +0.004 (−0.004 … +0.012) | −210 vs −210 ms | −0.001 (−0.023 … +0.020) | +0.12 (−0.27 … +0.49) | −0.003 (−0.022 … +0.015) |
| zero null, λ_max = 3, τ = q75 | 2.14 | λ = 3 (zero null) | −0.001 (−0.012 … +0.009) | −190 vs −190 ms | −0.003 (−0.029 … +0.023) | −0.16 (−0.84 … +0.15) | +0.006 (−0.014 … +0.024) |

Absolute values with the unconditional branch as released: the proposal at λ_max = 3, τ = q75 has adherence 0.802, timing −190 ms,
note accuracy 0.816, FAD 3.65; static λ = 3 has 0.797, −190 ms, 0.810, 3.97.

Controls for the temporal placement (zero null, λ_max = 3; the first three use the same average scale 2.14,
the fourth 2.03; schedules built by `src/exploration/schedules.py`, replayed by `src/exploration/infer_scheduled_cfg.py`):

| where the scale is spent | adherence (frame-exact) | melody timing | note accuracy (shift removed) | FAD |
|---|---|---|---|---|
| on the high-evidence tokens: the proposal's λ_t | 0.795 | −190 ms | 0.779 | 2.86 |
| anywhere: the same λ_t values, shuffled over time | 0.813 | −170 ms | 0.791 | 2.93 |
| evenly: one constant per codebook (its mean λ_t) | 0.809 | −180 ms | 0.764 | 2.78 |
| on the low-evidence tokens: the rule reversed (`05_anticipation_fixes.md`, B) | 0.885 | −110 ms | 0.739 | 2.59 |

The placement matters, in a consistent order: the less of the scale falls on the high-evidence tokens, the
less the melody runs ahead and the higher the frame-exact adherence.

![direction](../figures/pop909_explore_frontier_direction.png)

## Reading

1. **The rule reproduces static CFG at λ_max.** With τ at the 75th percentile it is indistinguishable from
   static CFG at λ = λ_max on every metric, to within about one point of adherence, although its average
   scale is only 2.1. With τ at the 95th percentile (average scale 1.6) it reproduces static λ = 2.
   Nothing moves off the static curve: the melody is exactly as early, the notes exactly as accurate.
2. **Why.** A constant scale already perturbs each token in proportion to its evidence
   (`00_evidence_diagnostics.md`, §3), and the top 10 % of tokens by evidence carry the whole effect of
   guidance (`02_knockouts.md`). The proposal keeps full strength on exactly those tokens and removes
   guidance where it had no effect anyway.
3. **A single τ is a per-codebook schedule.** With one τ for all codebooks the average scale is 1.94 /
   1.75 / 1.54 / 1.45 for codebooks 0…3, because the evidence shrinks from coarse to fine codebooks.
4. The small FAD advantage of the first row (−0.33, interval touching zero) is in line with using a
   smaller average scale; it comes with no change in adherence or timing.

## Verdict

In the settings tested here — λ_max = 3 and 6, τ at the 75th and 95th percentile of the evidence, per codebook
or shared, both unconditional branches — the rule coincides with static CFG at λ = λ_max: the same adherence,
timing and note accuracy with a smaller average scale. The held-out run confirms it on 859 melodies
(adherence −0.001, CI −0.004 … +0.001; FAD −0.03, CI −0.09 … +0.04; `../final_method.md`).

What the experiment establishes is the lever: the evidence does single out the tokens that decide the outcome
of guidance, and on those tokens more scale means an earlier melody. Turning the rule around — less scale where
the evidence is high — is the direction that moves off the static curve (+7.8 points of adherence on the
held-out melodies, CI +7.4 … +8.3); `05_anticipation_fixes.md` builds on it.
