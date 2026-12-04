# 05 — Holding guidance back where the evidence is high: clipped CFG, capped CFG, melody-aware schedule, delay

> **Note added later.** The gains on this page are frame-exact. The gain of the melody delay, and most of the gain of
> the reversed rule, are the constant offset described in `07_metric_audit.md`; the study of the local scale on the
> released model, under both readings, is `09_local_scale.md`.

**Hypothesis.** Static guidance over-shoots on high-evidence tokens: a token that is improbable under the
conditional model but far more improbable under the unconditional one (starting the next note a little
early) gets lifted above the probable ones. If guidance is held back exactly there, the gains of guidance
(right notes, production quality, text match) should survive without the early melody and the FAD cost.
This is the proposal turned around: less scale where the evidence is high, not more.

All runs: 50 exploration songs, one seed, zero null. Reference points:

| | adherence, frame-exact | adherence, ±128 ms | melody timing | note accuracy, shift removed | FAD | text match |
|---|---|---|---|---|---|---|
| no guidance (λ = 1) | 0.877 | 0.956 | −80 ms | 0.665 | 2.73 | 0.359 |
| static λ = 1.5 | 0.854 | 0.986 | −130 ms | 0.728 | 2.43 | 0.376 |
| static λ = 3 | 0.797 | 0.968 | −190 ms | 0.782 | 3.02 | 0.393 |

## A. Clipped CFG — a per-token (vocabulary-level) scale — `src/infer_clipped_cfg.py`

Eq. (1) is `log p~(a) = log p_c(a) + (λ − 1)·d(a)`. The evidence of every vocabulary entry is clipped
before it is scaled:

```
log p~(a) = log p_c(a) + (λ − 1) · min(d(a), clip)
```

Tokens the condition disfavours (`d < 0`) are suppressed as in CFG; tokens it favours are boosted by at
most `(λ − 1)·clip` nats. With `clip = 0` guidance only suppresses and never promotes a token over what the
conditional model gives it; `clip = ∞` is static CFG. Equivalently the scale becomes token-dependent:
λ for ordinary tokens, shrinking toward 1 where the evidence is extreme.

| λ | clip (nats) | adherence, frame-exact | adherence, ±128 ms | melody timing | note accuracy, shift removed | FAD | text match |
|---|---|---|---|---|---|---|---|
| 3 | 2 | 0.797 | 0.969 | −190 ms | 0.788 | 2.93 | 0.388 |
| 3 | 1 | 0.808 | 0.976 | −180 ms | 0.787 | 2.83 | 0.391 |
| 3 | 0.5 | 0.838 | 0.984 | −150 ms | 0.790 | 3.08 | 0.389 |
| 3 | 0.25 | 0.850 | 0.988 | −140 ms | 0.802 | 2.62 | 0.392 |
| 3 | 0.1 | 0.850 | 0.983 | −130 ms | 0.797 | 2.66 | 0.389 |
| 3 | **0** | **0.882** | **0.993** | −110 ms | 0.778 | 2.54 | 0.385 |
| 6 | 0.05 | 0.846 | 0.983 | −140 ms | 0.818 | 2.63 | 0.410 |
| 6 | 0 | 0.841 | 0.984 | −140 ms | 0.813 | 2.60 | 0.404 |
| 10 | 0 | 0.844 | 0.990 | −140 ms | 0.825 | 2.67 | 0.399 |

Paired against static CFG **at the same scale** (95 % CI):

| | Δ adherence, frame-exact | Δ note accuracy | Δ FAD | Δ text match |
|---|---|---|---|---|
| clip = 0, λ = 3 vs static λ = 3 | +0.085 (+0.070 … +0.100) | −0.004 (−0.044 … +0.035) | −0.48 (−1.25 … +0.04) | −0.008 (−0.033 … +0.015) |
| clip = 0.05, λ = 6 vs static λ = 6 | +0.063 (+0.046 … +0.080) | +0.023 (−0.008 … +0.052) | −0.45 (−0.92 … −0.12) | +0.005 (−0.018 … +0.030) |
| clip = 0, λ = 3 vs static λ = 1.5 | +0.028 (+0.011 … +0.046) | +0.050 (+0.005 … +0.094) | +0.11 (−0.28 … +0.49) | +0.008 (−0.023 … +0.039) |
| clip = 0, λ = 3 vs no guidance | +0.005 (−0.020 … +0.034) | +0.113 (+0.066 … +0.157) | −0.19 (−0.60 … +0.32) | +0.026 (−0.006 … +0.057) |

The tighter the clip, the less the melody runs ahead (−190 → −110 ms) and the lower the FAD, while note
accuracy and text match stay at the level of static λ = 3. `clip = 0` at λ = 3 is significantly better
than static λ = 1.5 — the best static point for FAD — on all three adherence measures, with FAD, quality
score and text match indistinguishable: it lies beyond the static curve.

## B. Evidence-capped CFG — the proposal's mirror image — `src/infer_capped_cfg.py`

`λ_t = λ_max − (λ_max − 1)·min(1, s_t / τ)`: full scale where the two models agree, none once the step's
evidence reaches τ.

| λ_max | τ (quantile of s_t) | mean λ_t | adherence, frame-exact | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|---|
| 3 | q75 | 1.59 | 0.884 | −100 ms | 0.678 | 2.54 | 0.348 |
| 3 | q90 | 2.03 | 0.885 | −110 ms | 0.739 | 2.59 | 0.362 |
| 3 | q95 | 2.30 | 0.872 | −120 ms | 0.735 | 2.64 | 0.380 |
| 3 | q99 | 2.67 | 0.805 | −160 ms | 0.745 | 2.97 | 0.387 |
| 6 | q90 | 3.77 | 0.848 | −150 ms | 0.771 | 2.77 | 0.369 |

This is the proposal's rule with one sign changed, and it leaves the static curve: with τ at the 90th
percentile, +8.8 points of frame-exact adherence over static λ = 3 (CI +6.9 … +10.7) and +8.5 over static
λ = 2, which has the same average scale. It gates whole steps, though: on a high-evidence step even the
tokens that should be suppressed are left alone, so less of the note accuracy and text match survives than
with clipping (0.739 and 0.362 against 0.778 and 0.385). The held-out run shows the same picture on 859
melodies: adherence 0.886 (+7.8 points over the proposal's rule, CI +7.4 … +8.3), timing −100 ms, note
accuracy 0.725 and text match 0.338, against 0.779 and 0.358 for clipping with `clip = 0`.

## C. Melody-aware schedule — `src/exploration/schedules.py` (`window`), `src/exploration/infer_scheduled_cfg.py`

The melody is an input, so its changes of pitch class are known. Scale 1 in a window before each change,
λ = 3 elsewhere:

| window before a change | adherence, frame-exact | adherence, ±128 ms | melody timing | note accuracy | FAD |
|---|---|---|---|---|---|
| 0.15 s | 0.823 | 0.973 | −170 ms | 0.769 | 2.88 |
| 0.30 s | 0.906 | 0.988 | −90 ms | 0.763 | 2.88 |

Switching guidance off for the 0.3 s before each change removes the anticipation completely and gives
+10.9 points of frame-exact adherence over static λ = 3 (CI +9.1 … +12.9) at unchanged FAD and text match.
This confirms the mechanism directly; as a method it needs the change points and a window length.

## D. Melody delay — `--melody-delay` of the runner, `src/infer_melody_delay.py`

The anticipation is nearly constant for a given λ, so the simplest counter is to hand the model the
melody a little later. The runner renders the delayed melody (`eval/data_pop909.py: delayed_chroma`, any
delay) or shifts the chromagram by whole frames; `MelodyDelay` in `src/infer_melody_delay.py` is the same
one-frame shift as a mixin for any input. Static CFG, zero null:

| λ | delay | adherence, frame-exact | adherence, ±128 ms | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|---|
| 1 | 0.064 s | 0.869 | 0.960 | −30 ms | 0.659 | 2.71 | 0.345 |
| 1.5 | 0.128 s | 0.936 | 0.986 | −20 ms | 0.737 | 2.54 | 0.377 |
| 2 | 0.128 s | 0.960 | 0.991 | −50 ms | 0.813 | 2.93 | 0.391 |
| 3 | 0.064 s | 0.869 | 0.976 | −130 ms | 0.798 | 2.99 | 0.377 |
| 3 | **0.128 s** | **0.959** | 0.991 | −70 ms | 0.791 | 3.04 | 0.389 |
| 3 | 0.192 s | 0.900 | 0.989 | −10 ms | 0.779 | 3.27 | 0.379 |

One chroma frame (0.128 s) of delay turns the early melody of static λ = 3 into the highest frame-exact
adherence of the whole exploration, +16.3 points (CI +14.5 … +18.1), at unchanged FAD, text match and note
accuracy. Without guidance a delay only hurts: the unguided model is on time, it just plays more wrong notes.
Static guidance has low timing *variance* (it starts every note at the earliest plausible moment), so a
constant shift lines it up very precisely.

## E. Combining clipping and delay

| (zero null, λ = 3) | delay | adherence, frame-exact | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|
| static | 0.128 s | 0.959 | −70 ms | 0.791 | 3.04 | 0.389 |
| clipped, clip = 0.25 | 0.128 s | 0.954 | −20 ms | 0.788 | 2.57 | 0.393 |
| clipped, clip = 0 | 0.064 s | 0.896 | −60 ms | 0.760 | 2.62 | 0.387 |

Clipped (0.25) + delay against static + delay: adherence −0.005 (−0.017 … +0.006), FAD −0.47
(−0.97 … +0.11), CLAP-based Fréchet distance −0.039 (−0.069 … −0.001), text match +0.004. Against static
λ = 1.5 + delay — the static setting with the same FAD — it has +1.8 points of adherence (+0.6 … +2.9)
and +5.1 points of note accuracy (+1.9 … +8.9). With `clip = 0` no boost at all is left to sharpen the
timing, and the frame-exact adherence saturates near 0.90.

Against MusicGen as released (static λ = 3), the combination — clipped CFG with
`clip = 0.25`, zero null, 0.128 s delay — has +15.7 points of frame-exact adherence (+14.0 … +17.4) and
−1.41 FAD (−1.88 … −0.71), with note accuracy, production quality and text match unchanged within noise.

## F. Real-audio melodies (50 Song Describer excerpts, standard demucs → chroma conditioning)

| | adherence, frame-exact | adherence, ±128 ms | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|
| no guidance (λ = 1) | 0.752 | 0.891 | −30 ms | 0.344 | 2.51 | 0.348 |
| static λ = 1.5 | 0.700 | 0.949 | −90 ms | 0.444 | 2.61 | 0.370 |
| static λ = 3 | 0.612 | 0.898 | −160 ms | 0.499 | 2.48 | 0.395 |
| static λ = 3, unconditional branch as released | 0.627 | 0.904 | −150 ms | 0.502 | 2.76 | 0.407 |
| static λ = 3, delay 0.128 s | 0.857 | 0.980 | −50 ms | 0.489 | 2.59 | 0.398 |
| clipped λ = 3, clip = 0 | 0.772 | 0.957 | −50 ms | 0.465 | 2.37 | 0.381 |
| clipped λ = 6, clip = 0 | 0.732 | 0.954 | −100 ms | 0.486 | 2.25 | 0.408 |

The same pattern with real music as the melody: guidance makes it early (−30 → −160 ms) and costs 14 points
of frame-exact adherence; clipping and the delay each undo it. (Here the note-accuracy target is the f0
track of the polyphonic source, a noisy reference, hence the lower absolute values.)

![timing](../figures/pop909_explore_timing_fixed.png)

## Verdict

- **The adaptive idea works once its direction is reversed and it is applied per token.** Clipped CFG beats
  static CFG at the same scale on adherence and FAD at no cost in note accuracy or text match.
- **A constant melody delay is the strongest single lever on frame-exact adherence**, and it is a static
  fix. It is complementary to clipping: the delay restores the timing, the clip restores the quality.
- Frozen for the full-scale run (`06_freeze.md`): clipped CFG with `clip = 0.25` and `clip = 0`, λ = 3,
  zero null, with and without a 0.128 s delay.

Reproduce: `src/scripts/exploration/05_anticipation_fixes.sh`.
Held-out confirmation of the frozen settings: `../final_method.md`.
