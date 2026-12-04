# 01 — Static CFG: what a constant scale does to a time-aligned melody

> **Note added later.** The adherence on this page is frame-exact only. `07_metric_audit.md` shows that guided MusicGen
> plays the melody one conditioning frame early; with that constant offset removed, guidance *raises* adherence.
> The static sweep is re-read under both readings in `08_static_tradeoff.md`.

**Question.** Before comparing anything with "the best static λ", what does a static λ do? The proposal
assumes that more guidance means more melody adherence at some cost in audio quality.

**Code.** `src/infer_static_cfg.py` (Eq. 1 with a constant λ, same float32 log-space numerics as all
variants), `src/infer_zero_null_cfg.py` (suffix `+zn`). Run: `src/scripts/exploration/01_static_cfg.sh`.
**Setup.** 50 exploration songs, one seed, λ ∈ {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10}, for the unconditional
branch as released and the zero null. λ = 1 is plain conditional sampling (no guidance); λ = 3 is MusicGen's default.

![static sweep](../figures/pop909_explore_static_sweep.png)

| λ (unconditional branch as released) | adherence, frame-exact | adherence, ±128 ms | melody timing | note accuracy, shift removed | FAD | production quality | text match |
|---|---|---|---|---|---|---|---|
| 1 | **0.877** | 0.956 | −80 ms | 0.665 | **2.73** | 7.46 | 0.359 |
| 1.5 | 0.852 | **0.982** | −130 ms | 0.768 | 2.98 | 7.76 | 0.387 |
| 2 | 0.812 | 0.975 | −170 ms | 0.781 | 3.38 | 7.71 | 0.387 |
| 3 | 0.797 | 0.966 | −190 ms | 0.810 | 3.97 | 7.70 | 0.384 |
| 6 | 0.767 | 0.941 | −210 ms | **0.826** | 3.61 | 7.74 | 0.399 |
| 10 | 0.761 | 0.936 | −220 ms | 0.812 | 3.92 | 7.72 | 0.400 |

(Columns are defined in `src/eval/metrics.py`. FAD on 50 clips is biased upwards and noisy in absolute
terms; differences between runs are paired and far more reliable.)

## Finding 1 — guidance does not raise frame-exact adherence, it lowers it

From λ = 1 to λ = 3 the frame-exact adherence drops by 8.0 points (paired 95 % CI −10.6 … −5.2), and it
keeps dropping. The same happens with the zero null, so this is not the API quirk.

## Finding 2 — the loss is timing: guidance makes the melody arrive early

![anticipation](../figures/pop909_explore_anticipation.png)

Around 502 clean note changes of the target melodies, the f0 track of the generated audio switches to
the new note about 70 ms before the target time without guidance, 130 ms before at λ = 1.5, 190 ms at
λ = 3 and 210 ms at λ = 6 (`src/eval/timing_analysis.py`). The best-matching shift of the whole f0
track tells the same story (−80 → −190 → −220 ms). The note is also *left* early, because the next
change is anticipated in turn.

Once the shift is tolerated the picture reverses: with a ±128 ms tolerance adherence peaks at λ = 1.5
(0.982 vs 0.956 without guidance), and the f0 note accuracy after removing the shift rises from 0.665
to 0.81 at λ = 3 (+14.6 points, CI +10.4 … +18.5). **Guidance improves which notes are played and
degrades when they are played.**

Why: shortly before a change, starting the next note already has a small probability under the
conditional model and practically none under the unconditional one, while holding the current note is
likely under both. Its evidence `d` is therefore large, and `(λ − 1)·d` lifts this improbable-but-evidential
event over the probable one. A 2 % conditional chance against 0.2 % unconditional becomes about 68 % at
λ = 3. Guidance turns the conditional model's timing uncertainty into a systematic early start.

Splitting the guidance (`03_dual_cfg.md`) confirms that this is the melody evidence: text-only guidance
leaves the timing at −80 ms, melody-only guidance moves it to −170 ms.

## Finding 3 — past λ ≈ 1.5 audio quality gets worse, and the API null makes it much worse

FAD is lowest at λ = 1–1.5. At the default λ = 3 it is 1.25 higher than without guidance for the
branch as released (CI +0.64 … +1.75). The zero null removes most of that cost: −0.95 FAD at λ = 3
(CI −1.39 … −0.11) with the same adherence. The audiobox production-quality score and the CLAP text
match gain most of their improvement between λ = 1 and 1.5 (+0.24 PQ, +0.025 text match at λ = 3).

## Finding 4 — the API null pushes the output away from pitch class C

With the constant-C null, guidance suppresses exactly the tokens that look like "C": accuracy on frames
whose target is C falls from 0.85 (λ = 1) to 0.73 (λ = 3) and 0.63–0.68 (λ ≥ 7), against 0.77 and
0.75 with the zero null, and the share of frames read as C in the output shrinks from 9.2 % to 7–8 %.

## Cross-checks

- `StaticCFG` (float32 log-probabilities) against upstream numerics (`vanilla`, fp16 logits) at λ = 3:
  all metric differences are zero within tight intervals (adherence −0.000, CI −0.005 … +0.004).
- Four seeds at λ = 3 (200 clips): adherence 0.792, timing −190 ms — the single-seed values hold.

## Verdict

"Adherence against quality across λ" is not the trade-off the proposal expects. With a static scale the
frame-exact frontier is just λ = 1 (best adherence, 0.877) and λ ≈ 1.5 with the zero null (best FAD);
everything beyond is worse on both. What guidance does offer — better notes, better production
quality, better text match — comes bundled with an early melody. A better guidance rule has to unbundle
them: **keep the gain in note accuracy without the anticipation**. All later variants use the zero null.
