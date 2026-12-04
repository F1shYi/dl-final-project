# Exploration notes

The log of the development phase: one page per variant that was tried, in the order it was tried. Everything
here runs on the 50 development clips (`pop909_explore`, `sdd_explore`) with one seed. The write-up of what was
kept, with the test-set results, is [`../final_method.md`](../final_method.md); it does not depend on these pages.
Each page has its script of the same name in `src/scripts/exploration/`.

Terms used in these pages: *zero null* — the unconditional branch gets a zero melody input, as in training
(method suffix `+zn`); *as released* — MusicGen's own unconditional branch, which gets a constant-C melody;
*adherence, frame-exact* — the melody adherence on the stems of the write-up; *exploration songs* — the
development set; *held-out sets* — the test sets (`pop909_final`, `sdd_final`).

| page | question | what came out |
|---|---|---|
| [00 — evidence diagnostics](00_evidence_diagnostics.md) | What does the evidence `d_t` look like in MusicGen-melody? | Small, 90 % of it about the melody, concentrated in the first codebook and at the start of a clip; it rises around note changes. The unconditional branch as released is a constant-C melody. |
| [01 — static CFG](01_static_cfg.md) | What does a constant scale do to a time-aligned melody? | Better notes, played early: frame-exact adherence falls with λ. The zero null removes most of the FAD cost. |
| [02 — knock-outs](02_knockouts.md) | On which tokens does guidance matter? | The 10 % of tokens with the highest evidence carry the whole effect; guiding everything except the top quarter keeps the timing. |
| [03 — dual CFG](03_dual_cfg.md) | Is it the text or the melody guidance? | The melody guidance. Separate scales expose the text / melody balance. |
| [04 — the proposal](04_adaptive_cfg.md) | A scale that grows with the evidence | Coincides with static CFG at λ_max with a smaller average scale; the placement of the scale matters, in the opposite direction. |
| [05 — holding guidance back](05_anticipation_fixes.md) | A scale that shrinks with the evidence: the rule reversed, clipped CFG, a melody-aware schedule, a melody delay | Each removes most of the early start; clipped CFG and the delay combine. |
| [06 — freeze](06_freeze.md) | What exactly is tested on the test sets? | Configurations and claims fixed beforehand, and their outcome. |
| [07 — metric audit](07_metric_audit.md) | Is the metric code right, and what does each number measure? | The code is right. Frame-exact adherence contains a constant offset: guided MusicGen plays the melody one conditioning frame early, inside its training alignment. Both readings are reported from here on. |
| [08 — static trade-off](08_static_tradeoff.md) | One constant scale: quality against control; joint or separate scales? | Control and per-clip quality saturate by λ ≈ 1.5 – 2 while FAD keeps rising. Text and melody compete, and the melody scale is what costs FAD: separate scales are worth having. |
| [09 — local scale](09_local_scale.md) | Where should the scale go up or down, by which criterion? | Up changes nothing. Down changes the outcome when it is placed where the melody is about to change, and best when only the promotion is lowered: the promotion hold. |

**Pages 00 – 06 are the log of the first phase and are kept as written.** Three things changed afterwards:
(1) their adherence numbers are frame-exact only, and `07_metric_audit.md` shows what that reading contains — the
gains they report for the melody delay and for the reversed rule are the constant offset; (2) they use the
"zero null" unconditional branch, while pages 07 – 09 and the write-up use MusicGen as released; (3) the files
`infer_capped_cfg.py`, `infer_clipped_cfg.py`, `infer_zero_null_cfg.py` and `infer_melody_delay.py` they point to
now live in `src/exploration/`, and their figures are rebuilt by `eval.plot_figures_log`.
