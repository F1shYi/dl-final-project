# 08 — Static CFG on MusicGen as released: the trade-off, and joint or separate scales

**Questions.** (1) With one constant guidance scale, is there a trade-off between music quality and
controllability? (2) Is one joint scale for text and melody enough, or should the two be scaled separately,
and what does that trade?

**Code.** `src/infer_static_cfg.py` (joint scale, Eq. 1), `src/infer_dual_cfg.py` (separate scales,
three branches: text + melody, text only, unconditional). MusicGen-melody as released; nothing else changed.
Measures as defined in `07_metric_audit.md`; adherence is given frame-exact and with the constant offset
removed. Run: `src/scripts/exploration/07_static_tradeoff.sh`.

## 1. One joint scale (859 held-out POP909 melodies)

| λ | adherence, frame-exact | adherence, offset removed | full mix, offset removed | note accuracy | text match | production quality | SongEval | FAD ↓ |
|---|---|---|---|---|---|---|---|---|
| 1 (no guidance) | **0.888** | 0.905 | 0.786 | 0.665 | 0.328 | 7.40 | 2.47 | **2.45** |
| 1.5 | 0.857 | 0.956 | 0.915 | 0.781 | 0.369 | 7.64 | 2.59 | 2.74 |
| 2 | 0.831 | **0.964** | 0.941 | 0.805 | 0.370 | **7.69** | 2.64 | 3.08 |
| 3 (default) | 0.808 | 0.961 | **0.946** | 0.819 | 0.383 | 7.68 | 2.67 | 3.42 |
| 6 | 0.789 | 0.952 | 0.939 | **0.822** | **0.392** | 7.68 | **2.68** | 3.62 |

Paired differences (95 % interval):

| step | adherence, offset removed | note accuracy | text match | production quality | FAD |
|---|---|---|---|---|---|
| λ 1 → 1.5 | +0.051 (+0.046 … +0.055) | +0.116 (+0.104 … +0.127) | +0.041 (+0.035 … +0.048) | +0.25 (+0.20 … +0.29) | +0.29 (+0.16 … +0.41) |
| λ 1.5 → 3 | +0.005 (+0.003 … +0.008) | +0.038 (+0.030 … +0.047) | +0.014 (+0.009 … +0.019) | +0.04 (+0.01 … +0.08) | +0.68 (+0.55 … +0.81) |
| λ 3 → 6 | −0.009 (−0.011 … −0.007) | +0.002 (−0.004 … +0.009) | +0.009 (+0.005 … +0.014) | −0.00 (−0.03 … +0.02) | +0.19 (+0.07 … +0.31) |

- **There is a trade-off, and it is lopsided.** Guidance buys control (melody and text) and per-clip quality
  (AudioBox, SongEval), and pays in distance to real music (FAD). Nearly all of the gain arrives between
  λ = 1 and 1.5; from 1.5 to 3 the melody adherence moves by half a point and the text match by 0.014 while
  the FAD rises by 0.68. Past λ = 2 the adherence falls again.
- **Two notions of quality disagree.** Per-clip scores rise with guidance and saturate; the set-level FAD
  worsens monotonically.
- **The frame-exact adherence falls with λ** (−0.080 from λ = 1 to 3) because the guided melody arrives one
  conditioning frame early (`07_metric_audit.md`); the pitch itself is right in 99.5 % of the frames away from
  note changes already at λ = 1.5.

The 50 development melodies give the same picture (12 scales from 1 to 10).

## 2. Separate scales for text and melody (50 development melodies)

`log p~ = log p_0 + λ_text·(log p_t − log p_0) + λ_melody·(log p_tm − log p_t)`; equal scales are Eq. (1).
Rows λ_text, columns λ_melody.

Adherence, offset removed:

| λ_text \ λ_melody | 1 | 1.5 | 2 | 3 | 6 |
|---|---|---|---|---|---|
| 1 | 0.901 | 0.952 | 0.964 | 0.965 | 0.943 |
| 3 | 0.882 | 0.950 | 0.957 | 0.959 | 0.948 |
| 6 | 0.794 | 0.928 | 0.954 | 0.953 | 0.942 |

Full-mix chroma similarity, offset removed (the melody must also dominate the mix):

| λ_text \ λ_melody | 1 | 1.5 | 2 | 3 | 6 |
|---|---|---|---|---|---|
| 1 | 0.820 | 0.934 | 0.950 | 0.960 | 0.939 |
| 3 | 0.705 | 0.904 | 0.940 | 0.949 | 0.943 |
| 6 | 0.590 | 0.802 | 0.885 | 0.924 | 0.937 |

Text match:

| λ_text \ λ_melody | 1 | 1.5 | 2 | 3 | 6 |
|---|---|---|---|---|---|
| 1 | 0.341 | 0.339 | 0.327 | 0.320 | 0.307 |
| 3 | 0.424 | 0.390 | 0.406 | 0.403 | 0.376 |
| 6 | 0.443 | 0.444 | 0.432 | 0.410 | 0.392 |

FAD (50 clips: the absolute level is biased upwards, the pattern over the grid is what counts):

| λ_text \ λ_melody | 1 | 1.5 | 2 | 3 | 6 |
|---|---|---|---|---|---|
| 1 | 2.51 | 3.62 | 3.97 | 5.00 | 5.15 |
| 3 | 2.26 | 2.49 | 3.03 | 3.58 | 4.41 |
| 6 | 2.24 | 2.30 | 2.32 | 2.69 | 3.71 |

The melody timing depends on λ_melody alone (−80, −140, −170, −190, −210 ms for λ_melody = 1 … 6, whatever
λ_text). Production quality and SongEval rise with λ_melody (7.47 → 7.74, 2.52 → 2.72) and hardly move with
λ_text.

- **The two controls compete.** More text guidance raises the text match and lowers the melody (full-mix
  similarity 0.934 → 0.802 at λ_melody = 1.5); more melody guidance raises the melody and lowers the text
  match (0.424 → 0.376 at λ_text = 3).
- **The FAD cost of guidance is a cost of the melody scale.** It rises steeply with λ_melody and *falls* with
  λ_text.
- **A joint scale cannot choose the balance.** Against the joint scale λ = 2, the pair λ_text = 6,
  λ_melody = 2 has +0.045 text match (95 % interval excludes 0), −1.06 FAD (excludes 0) and the same
  per-clip quality, at −0.012 adherence and −0.063 full-mix similarity. The joint scale that reaches a
  comparable text match (λ = 6 … 10: 0.40) has a FAD of 3.6 … 3.9 instead of 2.3. In the other direction,
  λ_text = 1, λ_melody = 3 keeps the melody of joint λ = 3 and loses 0.064 text match.
- The existing grid with the zero-melody unconditional branch (42 settings) shows the same three patterns.

## Verdict

1. With one scale there is a trade-off between control and FAD, but control and per-clip quality saturate by
   λ ≈ 1.5 – 2; the default λ = 3 pays FAD for almost nothing.
2. Separate scales are worth having: they expose a trade-off between the two modalities that a joint scale
   hides, and they show that the melody scale is the one that costs audio quality. A melody scale near 2 with
   a text scale of 3 – 6 is a better constant setting than any joint scale on text match and FAD, at a small
   cost in melody prominence.
3. For the local scale (`09_local_scale.md`) this means: the melody term is where adapting the scale should
   matter. It is studied on the joint scale (the proposal's setting) and on the melody scale with a constant
   text scale.
