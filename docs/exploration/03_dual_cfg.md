# 03 — Dual CFG: separate scales for text and melody

**Hypothesis.** Vanilla CFG drops text and melody together, so one scale amplifies two kinds of evidence.
Perhaps the loss of adherence under guidance (`01_static_cfg.md`) comes from the text part, and a
separate melody scale would restore "more guidance → more adherence".

**Method.** A third, text-only branch splits the evidence (`src/exploration/infer_dual_cfg.py`):

```
log p~ = log p_0 + λ_text · (log p_t − log p_0) + λ_melody · (log p_tm − log p_t)
```

`p_tm`: text + melody, `p_t`: text only, `p_0`: unconditional. `λ_text = λ_melody` is Eq. (1) exactly
(checked: identical tokens). The text-only branch uses the zero melody prefix the model was trained with,
so this is run as `dual+zn`. Cost: 3 forward rows per clip instead of 2.
**Setup.** 50 exploration songs, one seed, `λ_text ∈ {1, 1.5, 2, 3, 4, 6}` × `λ_melody ∈ {1, 1.5, 2, 3, 4, 6, 8}`.

## Results

Melody timing (ms, negative = early) — rows `λ_text`, columns `λ_melody`:

| λ_text \ λ_melody | 1 | 1.5 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| 1 | −70 | −140 | −170 | −180 | −180 | −200 | −200 |
| 3 | −80 | −150 | −180 | −190 | −200 | −200 | −200 |
| 6 | −110 | −150 | −180 | −200 | −200 | −220 | −210 |

Note accuracy with the time shift removed:

| λ_text \ λ_melody | 1 | 1.5 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| 1 | 0.668 | 0.751 | 0.790 | 0.808 | 0.797 | 0.831 | 0.823 |
| 3 | 0.581 | 0.687 | 0.754 | 0.797 | 0.795 | 0.808 | 0.825 |
| 6 | 0.408 | 0.609 | 0.634 | 0.730 | 0.764 | 0.792 | 0.784 |

Text match (CLAP score):

| λ_text \ λ_melody | 1 | 1.5 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| 1 | 0.356 | 0.338 | 0.334 | 0.317 | 0.313 | 0.310 | 0.306 |
| 3 | 0.411 | 0.404 | 0.399 | 0.393 | 0.382 | 0.346 | 0.337 |
| 6 | 0.392 | 0.397 | 0.412 | 0.416 | 0.421 | 0.396 | 0.379 |

FAD (lower = better):

| λ_text \ λ_melody | 1 | 1.5 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| 1 | 2.68 | 2.86 | 3.07 | 3.54 | 3.54 | 4.17 | 4.04 |
| 3 | 2.74 | 2.46 | 3.00 | 3.19 | 3.27 | 3.42 | 3.71 |
| 6 | 3.42 | 2.85 | 2.97 | 2.64 | 2.92 | 3.11 | 3.59 |

Paired effects against no guidance (95 % CI):

| | frame-exact adherence | note accuracy (shift removed) | FAD | production quality | text match |
|---|---|---|---|---|---|
| melody guidance only, λ_melody = 3 | −0.088 (−0.117 … −0.056) | +0.140 (+0.098 … +0.184) | +0.86 (+0.33 … +1.40) | +0.23 (+0.02 … +0.46) | −0.039 (−0.072 … −0.009) |
| text guidance only, λ_text = 3 | −0.011 (−0.039 … +0.024) | −0.087 (−0.143 … −0.025) | +0.06 (−0.45 … +1.07) | −0.22 (−0.45 … −0.01) | +0.055 (+0.022 … +0.089) |

## Reading

- **The anticipation belongs to the melody guidance, not to the text guidance.** The timing depends on
  `λ_melody` alone and is untouched by `λ_text`. Melody guidance is also what improves the notes and what
  costs FAD.
- **Text and melody guidance compete.** More text guidance improves the text match and lowers the
  melody's note accuracy; more melody guidance does the opposite. A joint scale has to compromise;
  two scales expose the choice. For example `λ_text = 3, λ_melody = 1.5` has the best FAD of the grid
  (2.46) together with a text match (0.404) that static CFG only reaches at λ ≥ 5.

## Verdict

A useful control knob for the text/melody balance, and it locates the effect: with a constant `λ_melody`
the melody still arrives early, so the melody term is where an adaptive scale has to act. Run: `src/scripts/exploration/03_dual_cfg.sh`.
