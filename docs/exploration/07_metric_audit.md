# 07 — Audit of the metrics: are they right, and what do they measure?

**Question.** Before judging any guidance rule: is the metric code correct, and which property of the output
does each number describe?

**Code.** `src/eval/metrics.py` (definitions), `src/eval/features.py` (per-clip features), `src/eval/stats.py`
(Fréchet distance, bootstrap), `src/tests/test_metrics.py` (the checks below, CPU only).

## 1. The code is correct

| check | result |
|---|---|
| `stats.frechet` against `‖Δμ‖² + tr(C₁ + C₂ − 2(C₁C₂)^½)` on random Gaussians | equal to 6 decimals; a set against itself gives 0 |
| bootstrap weights (Fréchet and kernel distance) against physically repeating the rows | equal |
| timing: a pitch track played 150 ms early | reads −150 ms, accuracy 1.0 at that lag |
| chroma metric against upstream `audiocraft/metrics/chroma_cosinesim.py` | same extractor and settings; the cosine of two one-hot frames is their equality |
| VGGish Fréchet distance against `audioldm_eval` | same backbone, no PCA, last ReLU removed, mean removed; our addition: both sides are level-normalised |
| chance level: generated clips scored against the melody of another clip | 0.08 |
| target frames without a sounding note (their target is arbitrary) | 2.3 % of the frames; `adh_mix` changes by 0.001 if they are masked |
| the conditioning melody itself through the whole measurement chain | adherence 0.98, note accuracy 0.96, timing −10 ms |

## 2. What each number describes

| metric | measures | property found |
|---|---|---|
| `adh_stem` (frame-exact) | pitch class per 128 ms frame of the generated stems against the conditioning melody, frame by frame | includes a constant time offset (Section 3) |
| `adh_mix` (frame-exact) | the same on the full mix: the metric of the MusicGen paper and of the proposal | same offset; also needs the melody to dominate the mix |
| `adh_stem_c`, `adh_mix_c` (new) | the same with a constant offset removed: each clip is read at its best whole-frame lag (−2 … +1) | rises with guidance and saturates near 0.96 |
| `adh_stem_in` (new) | `adh_stem` on frames at least two frames from a note change: pitch only | saturated on POP909 (0.96 unguided, 0.995 at λ = 1.5); real-audio melodies leave room (0.90 → 0.98 → 1.00) |
| `lag_ms`, `adh_f0_lag` | offset of the predominant-f0 track (10 ms resolution); note accuracy at that offset | strict: 0.67 unguided, 0.82 guided; also rewards a prominent, monophonic melody |
| `adh_tol` (±1 frame) | — | saturated (0.95 – 0.99 everywhere) and lenient; no longer reported |
| `fad_vgg` | distance of the *set* of clips to real music | on 50 clips: bias ≈ +1.0 and seed noise 0.17 (real music against real music reads 1.27 on 50 clips, 0.24 on 859); 50-clip differences rank runs (ρ = 0.87 with the full set) but cannot resolve 0.1 – 0.2 |
| AudioBox `pq`, `ce`, `cu` | per-clip production quality, enjoyment, usefulness | paired tests work on 50 clips (seed noise 0.05) |
| SongEval `se` (new) | per-clip song aesthetics, mean of five scores | real 10 s excerpts 3.2, generated 2.5 – 2.7; trained on full songs, so only differences are used |
| `clap_text` | CLAP similarity of text and audio | seed noise 0.004 with identical batches, about 0.015 between independently drawn runs |

Per-clip quality and Fréchet distance are two different notions of quality: from λ = 1 to λ = 3 the production
quality rises (7.40 → 7.68) while the Fréchet distance worsens (2.45 → 3.42).

## 3. The frame-exact adherence contains a constant offset

Reading the generated chroma `L` frames earlier or later than the target (859 test melodies, MusicGen as
released):

| | frame-exact (L = 0) | best lag per clip | clips whose best lag is one frame early | pitch only | f0 lag |
|---|---|---|---|---|---|
| λ = 1 (no guidance) | 0.888 | 0.905 | 25 % | 0.963 | −80 ms |
| λ = 1.5 | 0.857 | 0.956 | 87 % | 0.995 | −150 ms |
| λ = 2 | 0.831 | 0.964 | 97 % | 0.997 | −170 ms |
| λ = 3 | 0.808 | 0.961 | 99 % | 0.998 | −200 ms |
| λ = 6 | 0.789 | 0.952 | 100 % | 0.998 | −220 ms |

Under guidance the melody is reproduced almost perfectly, one conditioning frame (128 ms) early. Re-rendering
the target with sub-frame shifts gives the same optimum (−128 ms) for every guided run. The real-audio
benchmark shows the same (0.62 frame-exact, 0.89 at the best lag, λ = 3).

**Where one frame comes from.** The released checkpoints were trained with a chroma cache
(`conditioners.self_wav.chroma_stem.cache_path` is set in their `xp.cfg`). The cache cuts the chroma of a
training segment at `int(frame_rate · seek_time)` (`ChromaStemConditioner._extract_chroma_chunk`), so
conditioning frame *j* describes segment time *j*·128 ms − U with U uniform in [0, 128 ms): the conditioning
runs up to one frame behind the audio. An output up to one frame early is inside the training alignment; the
unguided model sits in the middle of it (80 ms), the guided model at its early edge and, on the f0 scale,
somewhat beyond.

**Checked without sampling** (`python -I -m eval.evidence_analysis alignment`; 138 real excerpts fed as tokens
while their melody is taken from the same recording a little earlier, so that the audio runs ahead of the
melody it is conditioned on):

| audio ahead of its melody by | −128 ms | −64 ms | 0 | +64 ms | +128 ms | +192 ms | +256 ms |
|---|---|---|---|---|---|---|---|
| NLL of the real tokens, conditional model (first codebook) | 3.184 | 3.152 | 3.141 | **3.137** | 3.144 | 3.165 | 3.211 |
| NLL under the guided distribution, λ = 3 (first codebook) | 4.708 | 4.333 | 4.113 | 4.005 | 3.956 | **3.948** | 4.181 |

The conditional model fits real music best when the audio is 0 – 128 ms ahead of the melody (flat minimum,
centre +64 ms): the alignment it was trained with. The guided distribution prefers audio that is 130 – 190 ms
ahead: guidance itself favours an early melody.

**Consequences.**

- Whether guidance "lowers" or "raises" melody adherence depends on whether a constant offset counts. Both
  readings are reported side by side from here on: *frame-exact* (the proposal's metric; time alignment
  matters) and *offset removed* (the melody up to a constant shift).
- A constant delay of the melody input removes the offset by construction (static CFG + one frame of delay:
  0.964 frame-exact, equal to static CFG read one frame early). It is a re-alignment, not a guidance method,
  and is not pursued.
- Earlier pages (01, 05, 06) state gains in frame-exact adherence only. Those of the delay and of the
  "reversed rule" are the offset: with the offset removed the reversed rule scores 0.926 against 0.966 for
  static CFG at the same λ.

Reproduce: `python -I -m tests.test_metrics`; `python -I -m eval.metrics <benchmark> --seeds 0` writes all columns.
