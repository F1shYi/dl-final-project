# 09 — A local guidance scale: where, in which direction, by which criterion

**Question.** Static CFG applies one scale to every token. A scale that may differ from position to position
contains the static one as a special case. Where should it go up, where down, decided by what, and with what
result?

**Code.** `src/exploration/` — one small rule per file, each a few lines around `guide()`; names as in
`src/common/methods.py`. Runs: `src/scripts/exploration/08_local_scale.sh`. Comparison with the static curve:
`python -I -m eval.compare <benchmark> --filter <method>/`.

**Setup.** MusicGen-melody as released. 50 development melodies of POP909, one seed, 300 runs in five rounds;
50 real-audio melodies (Song Describer) for the rules that mattered; the held-out sets for the converged ones
(Section 8). Measures as in `07_metric_audit.md`. Two readings of the melody adherence are given throughout:
*frame-exact* (time alignment counts) and *offset removed* (a constant shift of the melody does not count).
FAD on 50 clips only ranks large differences. Thresholds of a signal are per-codebook quantiles measured under
static λ = 3 (q75 of the step evidence: 0.07 / 0.042 / 0.026 / 0.021 nats).

Notation. Eq. (1) in conditional form: `log p~(a) = log p_c(a) + (λ − 1)·d_t(a)`. Guidance *promotes* the
candidates the condition favours (`d_t > 0`) and *suppresses* those it disfavours (`d_t < 0`).
`s_t = KL(p_c ‖ p_u)` is the evidence of a step.

Reference, constant scale:

| λ | frame-exact | offset removed | full mix | timing | note acc. | text | PQ | SongEval | FAD |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.877 | 0.899 | 0.796 | −80 ms | 0.665 | 0.359 | 7.46 | 2.51 | 2.73 |
| 1.5 | 0.852 | 0.948 | 0.903 | −130 ms | 0.768 | 0.387 | 7.76 | 2.67 | 2.98 |
| 2 | 0.812 | 0.966 | 0.947 | −170 ms | 0.781 | 0.387 | 7.71 | 2.65 | 3.38 |
| 3 | 0.797 | 0.963 | 0.955 | −190 ms | 0.810 | 0.384 | 7.70 | 2.70 | 3.97 |
| 6 | 0.767 | 0.944 | 0.938 | −210 ms | 0.826 | 0.399 | 7.74 | 2.64 | 3.61 |

## 1. Where guidance acts — knock-outs

Scale 3 on one group of positions, scale 1 on all others.

| guided positions | mean scale | frame-exact | offset removed | timing | note acc. | text | FAD |
|---|---|---|---|---|---|---|---|
| top 10 % by step evidence | 1.27 | 0.819 | 0.963 | −170 ms | 0.783 | 0.383 | 4.04 |
| bottom 75 % by step evidence | 2.22 | 0.877 | 0.929 | −110 ms | 0.738 | 0.369 | 2.86 |
| the 0.3 s before each melody change | 1.78 | 0.787 | 0.956 | −190 ms | 0.759 | 0.377 | 2.89 |
| all but the 0.3 s before a melody change | 2.22 | 0.898 | 0.940 | −100 ms | 0.804 | 0.387 | 3.37 |
| all but random windows of 0.3 s (control) | 2.32 | 0.831 | 0.957 | −160 ms | 0.789 | 0.390 | 3.37 |
| the 0.3 s after each melody change | 1.78 | 0.836 | 0.947 | −150 ms | 0.788 | 0.372 | 3.02 |
| first codebook only | 1.50 | 0.809 | 0.966 | −180 ms | 0.785 | 0.388 | 3.67 |
| codebooks 2 – 4 only | 2.50 | 0.824 | 0.957 | −170 ms | 0.782 | 0.375 | 3.15 |

One tenth of the positions — those with the highest evidence — produce everything static CFG does to the
melody, including the early start and the FAD cost. In time, these are the 0.3 s before a change of the
conditioning melody: guiding only there gives the full offset (−190 ms) and the full offset-removed adherence;
guiding everywhere *except* there keeps the melody on time. Windows of the same length at random times do
nothing of the kind. No codebook carries the effect alone.

## 2. Direction and criterion, one scale per position

`λ_t = λ_lo + (λ_hi − λ_lo)·ramp(x_t)` for a local signal `x_t` (`exploration/infer_local_cfg.py`), and
windows around the changes of the conditioning melody (`exploration/schedules.py`).

**Amplify where the signal is high (1 → 3).**

| signal | mean scale | frame-exact | offset removed | timing | note acc. | text | FAD |
|---|---|---|---|---|---|---|---|
| step evidence — the proposal's rule | 2.14 | 0.802 | 0.962 | −190 ms | 0.816 | 0.387 | 3.65 |
| step evidence, later ramp (q95) | 1.57 | 0.815 | 0.960 | −170 ms | 0.787 | 0.383 | 3.28 |
| step evidence, 1 → 6 | 3.61 | 0.772 | 0.950 | −210 ms | 0.825 | 0.396 | 3.73 |
| uncertainty of the conditional model, H(p_c) | 2.18 | 0.795 | 0.962 | −190 ms | 0.801 | 0.396 | 3.62 |

Every one of them is static CFG at its upper scale: against static λ = 3 the proposal's rule differs by
+0.005 (−0.004 … +0.014) frame-exact, −0.001 (−0.008 … +0.006) offset removed, +0.006 note accuracy, +0.003
text match. Amplifying beyond the default (1 → 6) gives static λ = 6. The scale on the other positions is
immaterial, and the default scale is already past saturation where it matters.

**Suppress where the signal is high (3 → 1).**

| signal | mean scale | frame-exact | offset removed | full mix | timing | note acc. | text | PQ | FAD |
|---|---|---|---|---|---|---|---|---|---|
| step evidence — the proposal reversed (q75) | 1.60 | 0.890 | 0.914 | 0.851 | −90 ms | 0.730 | 0.354 | 7.54 | 2.62 |
| step evidence (q90) | 2.08 | 0.866 | 0.939 | 0.900 | −120 ms | 0.752 | 0.355 | 7.57 | 2.68 |
| … the same scales shuffled over time (control) | 2.08 | 0.808 | 0.963 | 0.948 | −180 ms | 0.773 | 0.388 | 7.68 | 3.56 |
| … their mean per codebook (control) | 2.08 | 0.803 | 0.964 | 0.956 | −180 ms | 0.787 | 0.383 | 7.61 | 3.41 |
| uncertainty H(p_c) | 1.77 | 0.873 | 0.935 | 0.873 | −110 ms | 0.757 | 0.367 | 7.64 | 2.64 |
| a melody change within the next 0.3 s | 2.22 | 0.898 | 0.940 | 0.929 | −100 ms | 0.804 | 0.387 | 7.69 | 3.37 |
| a melody change within the next 0.2 s | 2.45 | 0.868 | 0.946 | 0.929 | −130 ms | 0.770 | 0.378 | 7.58 | 3.50 |
| by codebook: 1 / 1.5 / 2 / 3 | 1.88 | 0.876 | 0.943 | 0.877 | −110 ms | 0.751 | 0.390 | 7.74 | 2.87 |

- **Suppressing changes the outcome, and it is the placement that does it:** the same scales shuffled over
  time, or averaged per codebook, are static CFG again (reversed rule against its shuffle: +0.058 frame-exact,
  0.040 … 0.075).
- **The best criterion is the melody itself.** Lowering the scale where the conditioning melody is about to
  change keeps the note accuracy, text match and production quality of λ = 3 (differences to static λ = 3:
  −0.007, +0.003, −0.01, none significant) and moves the frame-exact adherence from 0.797 to 0.898 (+0.101,
  0.081 … 0.119). The step evidence finds the same positions less precisely and loses more of the note accuracy
  (−0.058) and of the text match (−0.029); the uncertainty behaves like the evidence.
- **With the offset removed, nothing is gained:** every row is 2 – 5 points below static λ = 3. The early
  start and the offset-removed gain of guidance are made at the same positions, so a per-position scale trades
  one for the other.
- **Scales below 1 need care.** Unconditional sampling (scale 0) before a change makes every clip on time
  (timing 0 ms) and ruins the rest (adherence 0.807, text 0.341, FAD 4.44); scale 0 at high-evidence steps
  loses the melody (0.302).

## 3. What to suppress: the promotion

Guidance does two things at a step, and they can be scaled apart:
`log p~ = log p_c + (λ↑_t − 1)·max(d_t, 0) + (λ↓ − 1)·min(d_t, 0)`. With constant scales
(`exploration/infer_split_cfg.py`): promotion alone (λ↑ = 3, λ↓ = 1) is static CFG for the melody — adherence
0.793 / 0.957, timing −200 ms, FAD 3.62; suppression alone (λ↑ = 1, λ↓ = 3) keeps the note accuracy (0.794),
text match (0.383) and production quality (7.69) of λ = 3 with the melody near its unguided timing (0.887 /
0.944, −110 ms) and a FAD of 2.72. The early start is made by promotion.

So only the promotion scale is made local, λ↓ = 3 everywhere:

| promotion scale λ↑_t | frame-exact | offset removed | full mix | timing | note acc. | text | PQ | SongEval | FAD |
|---|---|---|---|---|---|---|---|---|---|
| 3 → 1 with the step evidence (q75) | 0.885 | 0.951 | 0.899 | −120 ms | 0.798 | 0.382 | 7.71 | 2.65 | 2.80 |
| 1 → 3 with the step evidence (other direction) | 0.789 | 0.962 | 0.957 | −200 ms | 0.819 | 0.383 | 7.64 | 2.73 | 3.70 |
| 1 while a melody change is 0.3 s ahead | 0.873 | 0.947 | 0.916 | −120 ms | 0.810 | 0.382 | 7.75 | 2.72 | 3.27 |
| 0.5 while a melody change is 0.3 s ahead | 0.915 | 0.947 | 0.912 | −90 ms | 0.775 | 0.366 | 7.65 | 2.69 | 3.25 |
| 0 while a melody change is 0.3 s ahead | 0.919 | 0.929 | 0.899 | −40 ms | 0.777 | 0.378 | 7.68 | 2.68 | 2.91 |
| **0 while a melody change is 0.25 s ahead** | **0.932** | 0.938 | 0.916 | −50 ms | 0.788 | 0.383 | 7.69 | 2.71 | 3.14 |
| 0 while a melody change is 0.2 s ahead | 0.899 | 0.946 | 0.931 | −90 ms | 0.779 | 0.386 | 7.68 | 2.69 | 3.28 |
| 0 while a melody change is 0.4 s ahead | 0.910 | 0.915 | 0.881 | −30 ms | 0.777 | 0.377 | 7.64 | 2.66 | 2.71 |
| … changes read from the chromagram, 0.2 s | 0.912 | 0.948 | 0.927 | −90 ms | 0.817 | 0.385 | 7.61 | 2.72 | 3.04 |
| … changes read from the chromagram, 0.3 s | 0.909 | 0.930 | 0.900 | −80 ms | 0.788 | 0.394 | 7.60 | 2.65 | 3.34 |
| … first codebook only | 0.831 | 0.963 | 0.945 | −160 ms | 0.788 | 0.392 | 7.70 | 2.75 | 3.48 |
| … random windows instead (control) | 0.846 | 0.944 | 0.928 | −150 ms | 0.781 | 0.388 | 7.68 | 2.67 | 3.49 |

- **Holding only the promotion repairs the two weak rules of Section 2.** With the step evidence as criterion it
  beats the reversed rule at the same threshold on everything but timing: +0.037 offset-removed adherence
  (0.024 … 0.052), +0.068 note accuracy (0.034 … 0.105), +0.028 text match (0.006 … 0.050), +0.17 production
  quality. With the melody as criterion the scale can go to 0 without losing quality (unlike Section 2).
- **Promotion hold** — no promotion while a melody change is 0.25 s ahead — against static λ = 3: frame-exact
  adherence +0.135 (0.116 … 0.154), FAD −0.83 (−1.40 … −0.27), note accuracy −0.023, text match −0.001,
  production quality −0.01, SongEval +0.00 (none significant); offset-removed adherence −0.025
  (−0.039 … −0.013), full mix −0.039. Against no guidance: +0.055 frame-exact, +0.039 offset removed, +0.123
  note accuracy, +0.23 production quality, +0.19 SongEval (all significant). Against static λ = 1.5: +0.080
  frame-exact (0.056 … 0.101) and no significant difference elsewhere.
- Hold lengths of 0.2 – 0.4 s all work; 0.25 s is the best on these clips. Reading the changes from the
  conditioning chromagram, which any melody input provides, is as good as reading them from the notes.
- Holding one codebook is not enough, and random windows give half the effect by chance coverage.

## 4. Granularity: one scale per candidate token

| rule | frame-exact | offset removed | full mix | timing | note acc. | text | PQ | SongEval | FAD |
|---|---|---|---|---|---|---|---|---|---|
| bounded evidence (clipped CFG), λ = 4, clip 0.05 | 0.886 | 0.948 | 0.900 | −120 ms | 0.788 | 0.397 | 7.72 | 2.73 | 2.52 |
| clipped CFG, λ = 6, clip 0.1 | 0.854 | 0.965 | 0.933 | −140 ms | 0.821 | 0.398 | 7.71 | 2.69 | 2.94 |
| clipped CFG, λ = 6, clip 1 | 0.776 | 0.954 | 0.941 | −210 ms | 0.810 | 0.399 | 7.75 | 2.70 | 3.52 |
| by sign: promotion 0.75, suppression 6 | 0.908 | 0.940 | 0.870 | −100 ms | 0.792 | 0.389 | 7.74 | 2.70 | 2.50 |
| by plausibility: only candidates with p_c ≥ 0.01·max p_c | 0.796 | 0.963 | 0.959 | −190 ms | 0.810 | 0.384 | 7.70 | 2.68 | 3.96 |
| by plausibility, 0.1·max p_c | 0.824 | 0.967 | 0.957 | −160 ms | 0.822 | 0.379 | 7.54 | 2.61 | 3.33 |

Bounding the promotion of every candidate (`src/exploration/infer_clipped_cfg.py`) needs no knowledge of the
melody and no threshold per codebook. Clipped CFG (6, 0.1) against static λ = 2, which has the same
offset-removed adherence: +0.042 frame-exact (0.026 … 0.057), +0.040 note accuracy (0.010 … 0.072), +0.011
text match, FAD −0.44 (−0.96 … +0.06). It is the family that gives nothing up with the offset removed; its
frame-exact gain is a third of the promotion hold's. Not scaling the evidence of implausible candidates — the
proposal's "tail noise" taken per candidate — changes nothing at α = 0.01 and costs quality at α = 0.1: the
share of sampled tail tokens is 0.3 % at λ = 3 and is not what guidance costs.

## 5. Joint scale or separate scales

The rules of Sections 2 – 4 applied to the melody term only, text scale 3 (`exploration/infer_dual_*.py`):

| rule | frame-exact | offset removed | full mix | timing | note acc. | text | PQ | SongEval | FAD |
|---|---|---|---|---|---|---|---|---|---|
| constant, melody 2 | 0.812 | 0.957 | 0.940 | −170 ms | 0.801 | 0.406 | 7.68 | 2.66 | 3.03 |
| melody scale up with its evidence | 0.789 | 0.963 | 0.952 | −190 ms | 0.808 | 0.390 | 7.64 | 2.70 | 3.58 |
| melody scale down with its evidence (q90) | 0.872 | 0.935 | 0.865 | −120 ms | 0.737 | 0.413 | 7.55 | 2.60 | 2.33 |
| melody scale 1 before changes (0.3 s) | 0.902 | 0.940 | 0.913 | −100 ms | 0.788 | 0.394 | 7.65 | 2.70 | 3.22 |
| melody promotion down with its evidence | 0.886 | 0.940 | 0.847 | −110 ms | 0.780 | 0.416 | 7.72 | 2.69 | 2.61 |
| melody promotion hold (0.3 s) | 0.928 | 0.933 | 0.893 | −50 ms | 0.795 | 0.414 | 7.68 | 2.67 | 2.99 |
| clipped melody, λ_melody 6, clip 0.25 | 0.825 | 0.958 | 0.930 | −160 ms | 0.845 | 0.410 | 7.76 | 2.77 | 3.15 |
| text scale up with the text evidence (1 → 6), melody 2 | 0.826 | 0.960 | 0.915 | −160 ms | 0.762 | 0.422 | 7.65 | 2.70 | 2.30 |

The local rules behave the same on the melody term, and the text guidance they no longer touch shows as text
match: promotion hold on the melody against the joint promotion hold, +0.036 (0.018 … 0.057), everything else
unchanged; the reversed evidence rule keeps 0.413 instead of 0.355. Clipping the melody evidence with
λ_melody = 6 has, against joint static λ = 2, +0.064 note accuracy, +0.023 text match and +0.12 SongEval (all
significant) at the same adherence in both readings. A local *text* scale only moves along the text-scale axis.

## 6. Is it sharpening?

No. The entropy of the distribution the tokens are drawn from is 3.92 nats without guidance, 3.77 at static
λ = 1.5, 3.37 at λ = 3 and 3.55 with the promotion hold: the hold sharpens less than the scale it replaces. A
lower temperature sharpens far more (2.65 nats at 0.9, 1.73 at 0.8) and does not reproduce the result: static
λ = 1.5 at temperature 0.8 gains note accuracy (+0.066) and loses text match (−0.054, significant), SongEval
(−0.10, significant) and FAD (+0.95, significant); its frame-exact adherence does not move (+0.003).

## 7. Real-audio melodies (50 development clips of Song Describer)

Here the melody is the chromagram MusicGen extracts from a recording; it changes twice as often as a POP909
melody (26 changes per clip), and the changes are read from the chromagram.

| | frame-exact | offset removed | pitch only | full mix | timing | note acc. | text | PQ | SongEval | FAD |
|---|---|---|---|---|---|---|---|---|---|---|
| static λ = 1 | 0.752 | 0.767 | 0.909 | 0.540 | −30 ms | 0.344 | 0.348 | 7.30 | 2.42 | 2.51 |
| static λ = 1.5 | 0.712 | 0.895 | 0.984 | 0.653 | −100 ms | 0.477 | 0.383 | 7.58 | 2.50 | 2.27 |
| static λ = 2 | 0.668 | 0.908 | 0.996 | 0.668 | −130 ms | 0.497 | 0.391 | 7.52 | 2.50 | 2.49 |
| static λ = 3 | 0.627 | 0.883 | 0.997 | 0.671 | −150 ms | 0.501 | 0.407 | 7.66 | 2.49 | 2.76 |
| static λ = 6 | 0.595 | 0.861 | 0.991 | 0.658 | −190 ms | 0.499 | 0.402 | 7.64 | 2.50 | 3.01 |
| the proposal: scale up with the step evidence | 0.627 | 0.883 | 0.994 | 0.675 | −150 ms | 0.499 | 0.415 | 7.69 | 2.55 | 2.87 |
| reversed: scale down with the step evidence (q90) | 0.743 | 0.844 | 0.978 | 0.609 | −90 ms | 0.456 | 0.364 | 7.37 | 2.45 | 2.32 |
| scale 1 while a melody change is 0.2 s ahead | 0.757 | 0.875 | 0.993 | 0.641 | −70 ms | 0.490 | 0.402 | 7.71 | 2.56 | 2.44 |
| … random windows of 0.15 s (control) | 0.657 | 0.895 | 0.976 | 0.668 | −130 ms | 0.484 | 0.407 | 7.70 | 2.54 | 2.54 |
| promotion down with the step evidence | 0.748 | 0.854 | 0.958 | 0.579 | −70 ms | 0.458 | 0.398 | 7.70 | 2.57 | 2.09 |
| promotion hold, 0.15 s | 0.781 | 0.868 | 1.000 | 0.638 | −50 ms | 0.487 | 0.406 | 7.67 | 2.51 | 2.34 |
| **promotion hold, 0.2 s** | **0.803** | 0.844 | 0.992 | 0.627 | −50 ms | 0.482 | 0.406 | 7.58 | 2.51 | 2.41 |
| promotion hold, 0.25 s | 0.767 | 0.802 | 0.988 | 0.596 | −50 ms | 0.450 | 0.399 | 7.64 | 2.48 | 2.32 |
| … random windows of 0.2 s (control) | 0.717 | 0.871 | 0.985 | 0.643 | −100 ms | 0.482 | 0.408 | 7.73 | 2.57 | 2.32 |
| clipped CFG, λ = 6, clip 0.1 | 0.721 | 0.901 | 0.985 | 0.640 | −110 ms | 0.507 | 0.410 | 7.69 | 2.58 | 2.08 |
| separate scales: text 6, melody 2 | 0.659 | 0.885 | 0.976 | 0.614 | −140 ms | 0.463 | 0.435 | 7.66 | 2.55 | 2.08 |
| separate + promotion hold on the melody, 0.15 s | 0.781 | 0.868 | 0.993 | 0.639 | −50 ms | 0.491 | 0.418 | 7.69 | 2.51 | 2.50 |
| separate + clipped melody, λ_melody 6, clip 0.25 | 0.673 | 0.911 | 1.000 | 0.644 | −130 ms | 0.519 | 0.420 | 7.80 | 2.65 | 2.15 |

The pattern of POP909 repeats with a larger offset effect, because guidance costs more frame-exact adherence
here (0.752 → 0.627).

- The proposal's rule is static λ = 3 again, to the third decimal.
- Promotion hold (0.2 s) against static λ = 3: +0.176 frame-exact (0.152 … 0.201), offset removed −0.039
  (−0.054 … −0.026), note accuracy −0.020, text match −0.001, production quality −0.07 (none significant).
  Against no guidance it is better on every measure but FAD: +0.050 frame-exact, +0.077 offset removed, +0.138
  note accuracy, +0.058 text match, +0.28 production quality (all significant).
- The hold length has to fit the melody: with a change every 0.38 s on average, 0.25 s of hold leaves too
  little promotion (offset-removed adherence 0.802); 0.15 – 0.2 s is right. 0.2 s serves both benchmarks and is
  the default of `src/infer_hold_cfg.py`.
- Random windows gain part of the frame-exact adherence here (0.717), since a fifth of a second before a random
  time usually contains a change of such a melody; the placed windows gain twice as much.
- Clipped CFG and its separate-scale form keep the offset-removed adherence of the best constant scale and add
  per-clip quality: clipped melody (λ_melody 6, clip 0.25) against static λ = 2 has +0.030 text match, +0.28
  production quality, +0.15 SongEval and −0.34 FAD (all significant) at −0.024 full-mix similarity.

## 8. The rule from its own file: sensitivity, a negative hold scale, the share of the note

`src/infer_hold_cfg.py` reads the changes of the melody from the condition it is given and produces the same
tokens as the scheduled diagnostic used above (checked on batches of both benchmarks, and in
`tests/test_guidance.py`). 50 development melodies of POP909, λ = 3 unless stated:

| | frame-exact | offset removed | timing | note acc. | text | PQ | SongEval |
|---|---|---|---|---|---|---|---|
| hold 0.1 s | 0.822 | 0.959 | −170 ms | 0.794 | 0.385 | 7.66 | 2.73 |
| hold 0.15 s | 0.882 | 0.943 | −110 ms | 0.797 | 0.382 | 7.65 | 2.68 |
| hold 0.2 s (λ_hold = 0) | 0.912 | 0.948 | −90 ms | 0.817 | 0.385 | 7.61 | 2.72 |
| hold 0.25 s | 0.907 | 0.931 | −80 ms | 0.792 | 0.389 | 7.62 | 2.67 |
| hold 0.3 s | 0.909 | 0.930 | −80 ms | 0.788 | 0.394 | 7.60 | 2.65 |
| λ_hold = 1 | 0.844 | 0.957 | −140 ms | 0.804 | 0.393 | 7.69 | 2.73 |
| λ_hold = 0.5 | 0.880 | 0.944 | −120 ms | 0.813 | 0.376 | 7.58 | 2.69 |
| λ_hold = −1 | 0.937 | 0.953 | −70 ms | 0.822 | 0.380 | 7.54 | 2.67 |
| λ_hold = −3 | 0.945 | 0.956 | −60 ms | 0.806 | 0.376 | 7.55 | 2.61 |
| base scale λ = 2 | 0.934 | 0.941 | −70 ms | 0.808 | 0.359 | 7.49 | 2.57 |
| base scale λ = 4 | 0.883 | 0.945 | −100 ms | 0.826 | 0.403 | 7.70 | 2.65 |
| base scale λ = 6 | 0.861 | 0.955 | −130 ms | 0.819 | 0.398 | 7.74 | 2.69 |

- **A negative promotion scale during the hold** pushes the favoured candidates below their unconditional
  probability while the change is ahead. On these melodies it brings the two readings together: 0.937 / 0.953
  at λ_hold = −1. Four seeds (200 clips), against static λ = 3: +0.141 frame-exact (0.124 … 0.158), −0.009
  offset removed (−0.015 … −0.003), production quality −0.07 (−0.14 … +0.00); against λ_hold = 0: +0.019
  frame-exact (0.011 … 0.026).
- **On the real-audio melodies the same setting takes too much away**: hold 0.2 s with λ_hold = −1 has
  0.789 / 0.822 against 0.803 / 0.844 with λ_hold = 0, because a hold of 0.2 s before every change covers 45 %
  of such a melody.

**The hold limited to a share of the note** that ends at the change (`share`):

| | POP909: frame-exact | offset removed | full mix | real audio: frame-exact | offset removed | full mix |
|---|---|---|---|---|---|---|
| static λ = 1.5 | 0.852 | 0.948 | 0.903 | 0.712 | 0.895 | 0.653 |
| static λ = 3 | 0.797 | 0.963 | 0.955 | 0.627 | 0.883 | 0.671 |
| hold 0.2 s | 0.912 | 0.948 | 0.927 | 0.803 | 0.844 | 0.627 |
| hold 0.2 s, at most half the note | 0.917 | 0.948 | 0.945 | 0.782 | 0.899 | 0.665 |
| … with λ_hold = −1 | 0.937 | 0.950 | 0.944 | 0.796 | 0.877 | 0.661 |
| hold 0.3 s, at most half the note, λ_hold = −1 | 0.943 | 0.956 | 0.952 | 0.807 | 0.870 | 0.647 |
| hold 0.3 s, at most half the note | 0.924 | 0.949 | 0.943 | 0.760 | 0.891 | 0.666 |

With the limit, one setting serves both kinds of melody: hold 0.2 s over at most half the note has the
offset-removed adherence of static λ = 1.5 on both benchmarks (0.948 and 0.899) and is 6.5 and 7.0 points
better frame-exact; λ_hold = −1 adds 2 and 1.4 points frame-exact and costs 2 points with the offset removed
on the real-audio melodies only.

The size of the share, from the method file (λ = 3, λ_hold = 0):

| | POP909: frame-exact | offset removed | full mix | timing | real audio: frame-exact | offset removed | full mix | timing |
|---|---|---|---|---|---|---|---|---|
| hold 0.2 s, no limit | 0.912 | 0.948 | 0.927 | −90 ms | 0.803 | 0.844 | 0.627 | −50 ms |
| hold 0.2 s, at most a third of the note | 0.866 | 0.949 | 0.945 | −130 ms | 0.691 | 0.909 | 0.677 | −120 ms |
| **hold 0.2 s, at most half** | 0.917 | 0.948 | 0.945 | −90 ms | 0.782 | 0.899 | 0.665 | −70 ms |
| hold 0.2 s, at most two thirds | 0.915 | 0.949 | 0.941 | −90 ms | 0.802 | 0.873 | 0.647 | −50 ms |
| hold 0.3 s, at most half | 0.924 | 0.949 | 0.943 | −90 ms | 0.760 | 0.891 | 0.666 | −80 ms |
| the last third of every note (no length) | 0.874 | 0.950 | 0.941 | −120 ms | 0.715 | 0.896 | 0.678 | −100 ms |
| the last half of every note (no length) | 0.929 | 0.948 | 0.937 | −80 ms | 0.774 | 0.890 | 0.664 | −70 ms |
| base scale λ = 2, hold 0.2 s, at most half | 0.941 | 0.947 | 0.929 | −70 ms | 0.833 | 0.867 | 0.643 | −40 ms |

A third of the note is too little: the shortest notes are two melody frames (256 ms) long and a hold below
about 0.13 s does nothing (first table of this section). Half the note is enough on POP909 and a good balance
on the real-audio melodies; two thirds moves 2 points from the offset-removed to the frame-exact reading
there. With the share at one half the length matters little, and the rule can be stated without it ("no
promotion in the second half of a note"): 0.929 / 0.948 and 0.774 / 0.890. The default keeps both, hold 0.2 s
and share 0.5, so that long notes are guided for most of their length.

**Separate scales with the limited hold** (`dual_hold`, hold 0.2 s, share 0.5, λ_hold = 0):

| | POP909: frame-exact | offset removed | full mix | text | FAD | real audio: frame-exact | offset removed | full mix | text | FAD |
|---|---|---|---|---|---|---|---|---|---|---|
| joint λ = 3 with the hold | 0.917 | 0.948 | 0.945 | 0.381 | 3.42 | 0.782 | 0.899 | 0.665 | 0.406 | 2.53 |
| text 3, melody 3 | 0.892 | 0.946 | 0.934 | 0.391 | 3.54 | 0.743 | 0.880 | 0.661 | 0.431 | 2.52 |
| text 3, melody 2 | 0.931 | 0.941 | 0.921 | 0.394 | 2.59 | 0.850 | 0.867 | 0.630 | 0.413 | 2.10 |
| text 6, melody 2 | 0.934 | 0.942 | 0.870 | 0.431 | 2.39 | 0.819 | 0.843 | 0.588 | 0.439 | 1.81 |
| text 3, melody 2, no hold | 0.812 | 0.957 | 0.940 | 0.406 | 3.03 | 0.666 | 0.902 | 0.665 | 0.417 | 2.20 |

The hold does on the melody term what it does on the joint scale: against the same separate scales without
it, +0.119 and +0.184 frame-exact, −0.016 and −0.035 offset removed. With a melody scale of 2 there is less
promotion to begin with, so the hold costs more on the dense real-audio melodies than at scale 3.

**The hold and a bound per candidate at once** (`exploration/infer_hold_clipped_cfg.py`): the promoted evidence
is limited per position by the hold and per candidate by the clip of Section 4,
`(λ_t − 1)·min(max(d_t, 0), clip)`. Hold 0.2 s over at most half the note:

| | POP909: frame-exact | offset removed | full mix | PQ | FAD | real audio: frame-exact | offset removed | full mix | PQ | FAD |
|---|---|---|---|---|---|---|---|---|---|---|
| static λ = 1.5 | 0.852 | 0.948 | 0.903 | 7.76 | 2.98 | 0.712 | 0.895 | 0.653 | 7.58 | 2.27 |
| the hold alone, λ = 3 | 0.917 | 0.948 | 0.945 | 7.61 | 3.42 | 0.782 | 0.899 | 0.665 | 7.73 | 2.53 |
| clipped CFG alone, λ = 6, clip 0.1 | 0.854 | 0.965 | 0.933 | 7.71 | 2.94 | 0.721 | 0.901 | 0.640 | 7.69 | 2.08 |
| hold + clip 1.0, λ = 3 | 0.902 | 0.947 | 0.930 | 7.68 | 3.38 | 0.793 | 0.882 | 0.649 | 7.71 | 2.31 |
| hold + clip 0.25, λ = 3 | 0.894 | 0.948 | 0.917 | 7.74 | 2.88 | 0.810 | 0.870 | 0.617 | 7.72 | 2.16 |
| hold + clip 0.1, λ = 4 | 0.877 | 0.946 | 0.911 | 7.70 | 2.79 | 0.755 | 0.863 | 0.629 | 7.67 | 2.17 |
| hold + clip 0.1, λ = 6 | 0.877 | 0.951 | 0.911 | 7.76 | 2.84 | 0.745 | 0.887 | 0.625 | 7.75 | 2.20 |
| hold + clip 0.25, λ = 6 | 0.857 | 0.953 | 0.922 | 7.75 | 3.11 | 0.704 | 0.901 | 0.644 | 7.76 | 2.12 |
| hold (λ_hold = −1) + clip 0.1, λ = 6 | 0.865 | 0.945 | 0.912 | 7.78 | 2.93 | 0.770 | 0.883 | 0.634 | 7.74 | 2.13 |
| separate (text 3, melody 6) + hold + clip 0.25 | 0.863 | 0.960 | 0.920 | 7.75 | 2.95 | 0.733 | 0.895 | 0.618 | 7.72 | 2.11 |

The two limits act on the same quantity and do not add up. A bound of 0.1 nats leaves little promotion for the
hold to remove: added to clipped CFG the hold gains 2.3 points frame-exact and loses 1.5 with the offset removed
(both significant on POP909). Added to the hold, the clip takes the FAD from that of λ = 3 to that of
λ = 1.5 (−0.54, significant, and −0.37) and costs 3 – 5 points of full-mix similarity on both benchmarks
(significant). Hold + clip 0.25 at λ = 3 is static λ = 1.5 with a better timing on POP909 (+0.041 frame-exact,
+0.045 note accuracy, both significant; nothing else differs); on the real-audio melodies it loses 2.6 points
with the offset removed. Neither combination is better than the hold alone under both readings, so the rule
stays the hold alone.

**A scale by position in the clip** (`schedules.py`, kind `span`): without guidance in the first second, or
in the second half, the melody is as early as with it (−180 and −170 ms). Guidance only in the first two
seconds gives the text match of λ = 3 (0.389) with a mean scale of 1.4: text guidance acts early in a clip.

**The larger model** (`musicgen-melody-large`, same 50 melodies): static λ = 1 / 1.5 / 2 / 3 has 0.875 / 0.842
/ 0.809 / 0.798 frame-exact and 0.904 / 0.957 / 0.973 / 0.962 offset removed; the proposal's rule 0.806 /
0.971 (a constant scale again: no measure separates it from static λ = 2); the hold (0.2 s) 0.886 / 0.951,
+0.088 frame-exact against λ = 3 (0.069 … 0.108) and −0.012 offset removed; with λ_hold = −1 0.905 / 0.948.
With the hold limited to half the note: 0.890 / 0.951 (full mix 0.935 against 0.949), and 0.901 / 0.954 with
λ_hold = −1. On the 50 real-audio melodies the larger model has 0.762 / 0.719 / 0.634 frame-exact and 0.778 /
0.897 / 0.909 offset removed at static λ = 1 / 1.5 / 3, and 0.739 / 0.901 with the hold: +0.105 frame-exact
against λ = 3 (0.083 … 0.129) and −0.008 offset removed (not significant).

**Which part of the hold matters** (`cwindow` with `until`: the window stops before the change; λ = 3, no
limit on the share). Frame-exact / offset removed on POP909 and on the real-audio melodies: the last 0.1 s
alone 0.822 / 0.959 and 0.686 / 0.908; the stretch from 0.2 to 0.1 s alone 0.813 / 0.972 and 0.668 / 0.913;
from 0.3 to 0.1 s 0.831 / 0.973; from 0.15 to 0.05 s 0.828 / 0.964; from 0.2 to 0.05 s 0.857 / 0.954 and
0.747 / 0.877; the whole 0.2 s 0.912 / 0.948 and 0.803 / 0.844 (static λ = 3: 0.797 / 0.963 and
0.627 / 0.883). The halves do not add up, and releasing the promotion 50 ms before the change loses half of
the frame-exact gain (−0.056, −0.068 … −0.043, and −0.055, −0.077 … −0.034): the hold must reach the change
without a gap. The partial windows keep the offset-removed adherence of λ = 3 or raise it slightly (+0.009
and +0.030 for the early half, both significant).

**The unconditional branch** (`hold+zn`): with a zero melody in the unconditional branch instead of the
released constant one, the hold with its defaults has 0.897 / 0.944 on POP909 and 0.726 / 0.898 on the
real-audio melodies, against 0.797 / 0.965 and 0.612 / 0.889 for static λ = 3 with the same branch: +0.100
(0.079 … 0.120) and +0.114 (0.090 … 0.137) frame-exact, −0.021 (−0.033 … −0.008) and +0.010 (not significant)
offset removed. The rule does not depend on that choice.

## 9. Held-out check

The rules this page converged on were generated once on the held-out sets (859 POP909 melodies, 656 real-audio
melodies; `src/scripts/run_final.sh`). The tables and the figure are in
[`../final_method.md`](../final_method.md), Section 5.7, and every run is in `outputs/metrics/report.md`.
What the development clips showed holds there with tight intervals:

| | POP909: frame-exact | offset removed | FAD | real audio: frame-exact | offset removed | FAD |
|---|---|---|---|---|---|---|
| static λ = 1.5 | 0.857 | 0.956 | 2.74 | 0.712 | 0.890 | 1.86 |
| static λ = 3 | 0.808 | 0.961 | 3.42 | 0.620 | 0.889 | 2.62 |
| the proposal | 0.812 | 0.962 | 3.40 | 0.628 | 0.891 | 2.58 |
| the proposal reversed | 0.877 | 0.940 | 2.51 | 0.761 | 0.850 | 1.87 |
| promotion down with the step evidence | 0.886 | 0.945 | 2.43 | 0.765 | 0.866 | 1.65 |
| promotion hold, no limit on the share | 0.912 | 0.945 | 3.08 | 0.796 | 0.849 | 2.01 |
| **promotion hold** (0.2 s, at most half the note) | 0.912 | 0.948 | 3.29 | 0.758 | 0.889 | 2.39 |
| … with λ_hold = −1 | 0.936 | 0.953 | 3.39 | 0.806 | 0.884 | 2.49 |
| clipped CFG, λ = 6, clip 0.1 | 0.859 | 0.961 | 2.54 | 0.713 | 0.901 | 1.78 |
| separate scales, text 3, melody 2 | 0.834 | 0.964 | 2.58 | 0.666 | 0.900 | 2.02 |
| **separate scales + promotion hold**, text 3, melody 2 | 0.937 | 0.949 | 2.48 | 0.840 | 0.872 | 1.75 |

The larger model on the same held-out sets (`run_large_model.sh`): static λ = 3 0.815 / 0.970 and
0.638 / 0.920, the hold 0.900 / 0.954 and 0.752 / 0.896: +0.085 and +0.114 frame-exact, −0.016 and −0.024 offset
removed, no significant change in text match, the FAD lower by 0.05 (not significant) and 0.13.

Promotion hold against static λ = 3: +0.104 (0.099 … 0.109) and +0.138 (0.131 … 0.146) frame-exact, −0.013
(−0.015 … −0.010) and −0.000 (−0.005 … +0.005) offset removed, with no significant loss of note accuracy,
text match or per-clip quality on either set and a FAD lower by 0.13 and 0.22. A second seed reproduces it
(two seeds pooled: +0.104 and +0.140 frame-exact, −0.013 and −0.001 offset removed; the costs that twice the
clips resolve are below one point: text match −0.004 on POP909, note accuracy −0.007 on real audio). On
separate scales (text 3, melody 2) the hold has a FAD at or near that of no guidance (two seeds: 2.51 against
2.39 on POP909, a significant +0.12; 1.73 against 1.82 on real audio, not significant) and is above no
guidance on every other measure; against the same scales without the hold it has
+0.102 and +0.174 frame-exact at −0.015 and −0.028 with the offset removed.

## Verdict

- **Amplifying is not it.** A scale that rises with a local signal is a constant scale in effect, on every
  benchmark and model size tried.
- **Suppressing is, when it is placed and aimed:** placed just before the conditioning melody changes, aimed at
  the promotion of favoured candidates only, and limited to half of the ending note. That is the rule of
  `src/infer_hold_cfg.py`. It trades nothing that guidance buys for 10 – 14 points of frame-exact adherence;
  with the constant offset removed it is level with static λ = 3 on real audio and 1.3 points below on POP909.
- **On separate scales the hold goes on the melody term,** and with a melody scale of 2 it has a FAD at or
  near that of no guidance with a frame-exact adherence of 0.938 and 0.839; the price against static λ = 3 is
  1.2 – 1.5 points of offset-removed adherence and 2.3 – 3.2 points of note accuracy.
- **The step evidence has a use after all,** reversed and on the promotion: it gives most of what guidance
  buys at the FAD of no guidance (one seed). Clipped CFG, the per-candidate form, gives static λ = 2 at a FAD lower by
  0.4 – 0.5.
- Not useful as criteria for the timing: the codebook, the position in the clip, the uncertainty of the
  conditional model (it behaves like the evidence). Not useful as additions: a boost after the change, a
  plausibility gate, a lower temperature, the hold and the clip together.
