# 06 — Freeze before the full-scale run

> **Note added later.** The claims frozen here were stated on the frame-exact adherence and with the "zero null"
> unconditional branch. They hold as measured; what they mean changed with `07_metric_audit.md`. The held-out check of
> the local scale on the released model is in `09_local_scale.md` and `../final_method.md`.

Written on 2026-11-30 after the exploration on 50 POP909 songs (and 50 Song Describer excerpts), **before** any
clip of the held-out sets was generated. Everything below is fixed; the held-out sets are generated once, one seed.

## Configurations

Held-out POP909 melodies (`pop909_final`, 859 songs) — `src/scripts/run_final.sh`:

| group | method | settings |
|---|---|---|
| static CFG as released | `static` | λ ∈ {1, 1.5, 2, 3, 6} |
| static CFG, zero null | `static+zn` | λ ∈ {1.5, 2, 3, 6} |
| the proposal | `adaptive`, `adaptive+zn` | λ_max = 3, τ = 75th percentile of the evidence per codebook (0.07 / 0.042 / 0.026 / 0.021 nats; zero null: 0.044 / 0.03 / 0.02 / 0.016) |
| clipped CFG | `clipped+zn` | (λ, clip) ∈ {(3, 0.25), (3, 0), (6, 0)} |
| melody delay | `static+zn` | λ ∈ {1.5, 3}, delay 0.128 s |
| clipped CFG + melody delay | `clipped+zn` | (3, 0.25) with delay 0.128 s; (3, 0) with delay 0.064 s |

Held-out real-audio melodies (`sdd_final`, 656 excerpts): `static` λ = 3; `static+zn` λ ∈ {1, 1.5, 3};
`adaptive+zn` as above; `clipped+zn` (3, 0.25) and (3, 0); `static+zn` λ = 3 and `clipped+zn` (3, 0.25), each with a
delay of one chroma frame (0.128 s).

## Claims to be tested, and what counts

All comparisons are paired over songs (bootstrap, 1000 replicates, 95 % intervals).

1. **The proposal ties static CFG.** `adaptive` against `static` at λ = λ_max = 3 (same null): tie if the interval
   of the adherence difference lies within ±1.5 points and the FAD interval contains 0.
2. **Guidance makes the melody early.** Melody timing of `static` moves monotonically earlier from λ = 1 to λ = 6,
   and frame-exact adherence at λ = 3 is below λ = 1 with an interval excluding 0.
3. **The zero null improves quality.** `static+zn` against `static` at λ = 3: FAD interval below 0, adherence
   interval within ±1.5 points.
4. **Clipped CFG beats static CFG at the same scale.** `clipped+zn` (3, 0.25) and (3, 0) against `static+zn` λ = 3:
   win if the adherence interval is above 0 and the FAD interval is not above 0; text match and production quality
   are reported and must not be significantly worse for a "no cost" statement.
5. **With the delay, clipping keeps the adherence and improves quality.** `clipped+zn` (3, 0.25) + delay against
   `static+zn` λ = 3 + delay: adherence interval within ±1.5 points and FAD interval below 0.
6. **Against MusicGen as released.** The combination — clipped CFG (3, 0.25), zero null, 0.128 s delay — against
   `static` λ = 3: adherence and FAD differences with their intervals.

Primary adherence metric: frame-exact stem-chroma accuracy (`adh_stem`); primary quality metric: FAD on VGGish
embeddings (`fad_vgg`). Tolerant adherence, melody timing, note accuracy with the shift removed, CLAP-based
distances, production quality and text match are reported alongside. A claim that fails is reported as failed.

## Addendum (after the first held-out pass)

- **One configuration added**: the proposal's rule with its direction reversed, `capped+zn` with λ_max = 3 and τ at
  the 90th percentile of the evidence per codebook (0.1 / 0.062 / 0.036 / 0.027 nats). The setting comes from the
  exploration songs (`05_anticipation_fixes.md`, B: the τ with the highest frame-exact adherence); it was generated
  once on both held-out sets.
- **The larger model**, `facebook/musicgen-melody-large`, was run on the 50 exploration songs with the frozen
  settings (`src/scripts/run_large_model.sh`).
- **`src/infer_melody_delay.py`** packages the one-frame delay as a mixin (method suffix `+delay`). On the
  50 exploration songs `clipped+zn+delay` reproduces the frozen configuration (adherence 0.957 against 0.954, timing −20 ms for both).

## Outcome

Paired differences with 95 % intervals. All six claims hold on both held-out sets.

| claim | POP909, 859 melodies | Song Describer, 656 melodies |
|---|---|---|
| 1. the proposal ties static CFG at λ = λ_max | adherence −0.001 (−0.004 … +0.001) with the zero null and +0.004 (+0.001 … +0.006) with the unconditional branch as released; FAD −0.03 (−0.09 … +0.04) and −0.03 (−0.11 … +0.07) | adherence −0.000 (−0.004 … +0.003); FAD −0.01 (−0.09 … +0.07) |
| 2. guidance makes the melody early | timing −80, −150, −170, −200, −220 ms for λ = 1, 1.5, 2, 3, 6; adherence at λ = 3 against λ = 1: −0.080 (−0.085 … −0.075) | timing −30, −110, −170 ms for λ = 1, 1.5, 3; adherence −0.125 (−0.136 … −0.115) |
| 3. the zero null improves quality | FAD −0.75 (−0.88 … −0.60); adherence +0.001 (−0.002 … +0.004) | FAD −0.59 (−0.74 … −0.42); adherence −0.006 (−0.010 … −0.002) |
| 4. clipped CFG beats static CFG at the same scale | clip 0.25: adherence +0.050 (+0.046 … +0.054), FAD −0.32 (−0.41 … −0.22); clip 0: adherence +0.071 (+0.067 … +0.076), FAD −0.34 (−0.45 … −0.23) | clip 0.25: adherence +0.092 (+0.085 … +0.098), FAD −0.27 (−0.38 … −0.16); clip 0: adherence +0.136 (+0.128 … +0.144), FAD −0.45 (−0.56 … −0.33) |
| 5. with the delay, clipping keeps the adherence and improves quality | adherence −0.006 (−0.010 … −0.003); FAD −0.23 (−0.33 … −0.14) | adherence +0.002 (−0.006 … +0.009); FAD −0.32 (−0.42 … −0.21) |
| 6. clipped CFG + zero null + delay against MusicGen as released | adherence +0.143 (+0.138 … +0.148); FAD −1.03 (−1.16 … −0.88) | adherence +0.255 (+0.244 … +0.265); FAD −0.98 (−1.10 … −0.81) |

The configuration of the addendum, the proposal's rule reversed, against the proposal's rule itself (same
statistic, same λ_max): adherence +0.078 (+0.074 … +0.083), timing −100 against −200 ms, FAD −0.25
(−0.37 … −0.14) on POP909; adherence +0.154 (+0.146 … +0.161), timing −50 against −170 ms, FAD −0.22
(−0.36 … −0.09) on Song Describer.

Claim 4 is a win on adherence and FAD with a small price in text match, so it is not stated as free of cost:
−0.008 (−0.015 … −0.002) for clip 0.25 and −0.022 (−0.028 … −0.016) for clip 0 on POP909; −0.008 and −0.023 on
Song Describer. Production quality is unchanged for clip 0.25 and 0.05 lower for clip 0.

**Chroma similarity of the full mix**, the measure of the MusicGen paper, was computed for every run but is not
among the measures listed above; it is reported in the write-up next to the adherence on the stems. It agrees
on claims 2, 3 and 6 in direction and adds two things. The zero null lowers it by 2.4 points on POP909 and 1.9
on Song Describer. And for claim 5 it separates the two delayed settings: with the delay, clipped CFG is 5.1
points below static CFG on POP909 (4.1 … 6.1) and 4.1 points below on Song Describer (3.1 … 5.2), while the
adherence on the stems is equal.

All metrics and every paired comparison: `outputs/metrics/pop909_final_report.md` and
`outputs/metrics/sdd_final_report.md` (written by `src/scripts/make_figures.sh`). Discussion: `../final_method.md`.
