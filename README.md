# A local guidance scale for melody-conditioned music generation

A training-free study of the classifier-free-guidance scale in MusicGen-melody (Meta's audiocraft). The project
proposal (`docs/Project_Proposal.pdf`) asks whether a guidance scale that adapts locally can do better than
one constant scale λ. The study answers three questions with MusicGen exactly as released: what a constant
scale trades; where, in which direction and by which criterion a local scale should move; and whether the
resulting rule carries over to separate scales for text and melody.

**Start with [`docs/final_method.md`](docs/final_method.md)**: a self-contained write-up of the motivation, the
questions, the method, the results and the conclusion.

**Result in short.** MusicGen under guidance plays the conditioning melody about one frame early, so the
study reports melody adherence twice: frame by frame, and with a constant offset removed.

- A constant scale saturates early: control and per-clip quality stop improving at λ ≈ 1.5 – 2, the FAD keeps
  rising.
- The proposal's rule (scale up with the evidence of the step) is static CFG to within 0.01.
- What helps is the opposite, placed precisely: hold back the *promotion* of favoured tokens for up to 0.2 s
  *before the conditioning melody changes* (`src/infer_hold_cfg.py`). On the held-out sets, against static λ = 3:

| | frame-exact adherence | offset-removed adherence | melody timing | note accuracy | text match | FAD |
|---|---|---|---|---|---|---|
| POP909, 859 melodies | 0.808 → 0.912 (**+0.104**) | 0.961 → 0.948 | −200 → −100 ms | +0.005 | −0.003 | −0.13 |
| real audio, 656 melodies | 0.620 → 0.758 (**+0.138**) | 0.889 → 0.889 | −170 → −90 ms | −0.004 | −0.000 | −0.22 |

- With separate scales for text and melody (3 and 2) and the same hold on the melody term
  (`src/infer_dual_hold_cfg.py`), the FAD is at or near that of no guidance (2.51 against 2.39, and 1.73
  against 1.82, over two seeds) while every other measure is above no guidance, and the frame-exact adherence
  is 0.938 and 0.839.
- A second seed on both held-out sets reproduces the table (+0.104 and +0.140 frame-exact, −0.013 and −0.001
  offset removed, two seeds pooled). On the larger model (3.3 B) the same settings give +0.085 and +0.114
  frame-exact and −0.016 and −0.024 offset removed on the same sets.

![held-out results](docs/figures/held_out.png)

## Repository layout

```
docs/
  Project_Proposal.pdf      the proposal
  final_method.md           the write-up (self-contained)
  figures/                  figures of the write-up
  exploration/              log of the development, one page per question (07 - 09 are the pages of this study)
dataset/                    POP909, SongDescriber                      (created by download_data.sh)
outputs/                    manifests, runs, features, metrics         (created by the scripts)
requirements.txt            pinned Python environment
src/
  musicgen/                 clone of facebookresearch/audiocraft @ 896ec7c, never edited
  infer_base.py             vanilla MusicGen inference in one file; identical tokens to upstream
  infer_static_cfg.py       one constant scale, Eq. (1): the baseline of every comparison
  infer_dual_cfg.py         separate constant scales for text and melody
  infer_adaptive_cfg.py     the proposal: the scale grows with the evidence of the step
  infer_hold_cfg.py         promotion hold: the local rule the study converged on
  infer_dual_hold_cfg.py    the same on the melody term, with separate scales
  generate.py               command line: one clip with any method
  common/                   method registry, audio I/O, seeding, GPU selection, provenance
  eval/                     datasets, generation runner, metrics, analyses, figures
  exploration/              every other rule that was tried, one small file each
  scripts/                  bash entry points; scripts/exploration/ mirrors docs/exploration/
  tests/                    parity with upstream, formulas of the rules, metric code against known answers
```

Each `infer_*.py` holds one method and nothing else. A guidance rule subclasses `MusicGenInference` and
overrides `guide()`, the function that implements Eq. (1). Recording what a rule did during generation
(evidence, applied scale, the sampled token's evidence) is done from outside, in `src/eval/tracing.py`.

## 1. Environment

Tested on Linux x86-64 with NVIDIA GPUs that need a recent PyTorch (CUDA 13 build). Everything heavy — the
conda distribution, the environment and all caches (pip, Hugging Face, torch hub) — is placed under
`/opt/dlami/nvme/lynn`; set `ACFG_HOME` before running the scripts to use another location.

```bash
bash src/scripts/setup_env.sh    # Miniforge -> env "acfg" (Python 3.12, ffmpeg) -> pinned pip packages -> audiocraft clone
bash src/scripts/check_env.sh    # prints versions, checks the GPU and that the clone is untouched
bash src/scripts/run_tests.sh    # metric code, parity with upstream MusicGen, rule formulas, traces (downloads the model)
```

`setup_env.sh` does the following:

1. installs Miniforge into `$ACFG_HOME/miniforge3` (batch mode: no `conda init`, no change to shell profiles);
2. creates the env `acfg` with Python 3.12 and ffmpeg from conda-forge;
3. installs `requirements.txt` — torch 2.14.1+cu130, torchaudio 2.11.0+cu130, numpy 1.26.4, transformers 4.57.6,
   demucs 4.1.0 and the evaluation packages — plus xformers 0.0.36 / mslk 1.4.0+cu130 without dependency
   resolution (audiocraft imports xformers but runs its attention through PyTorch);
4. clones `https://github.com/facebookresearch/audiocraft` into `src/musicgen` at commit
   `896ec7c47f5e5d1e5aa1e4b260c4405328bf009d`;
5. fetches the SongEval toolkit (`github.com/ASLP-lab/SongEval` @ `848fb2f`) and the source of its MuQ backbone
   (`muq` 0.1.0 from PyPI) into `$ACFG_HOME/third_party`; they are loaded from there, not installed;
6. registers `src/` and `src/musicgen/` in the env through a `.pth` file.

audiocraft's own `requirements.txt` (torch 2.1.0, xformers < 0.0.23, …) is deliberately not used: those
versions do not exist for Python 3.12 and do not support these GPUs. The clone is never installed or modified.

All scripts source `src/scripts/env.sh`, which puts the env on `PATH`, points every cache to
`$ACFG_HOME/.cache`, and defines the interpreter call used everywhere: `python -I` (isolated mode, so nothing
in a downloaded dataset can be imported by accident) with bytecode written to the cache instead of the clone.

Pretrained models are downloaded on first use into `$ACFG_HOME/.cache`:

| model | source | used for |
|---|---|---|
| MusicGen-melody (1.5 B) | Hugging Face `facebook/musicgen-melody` @ `68d653a` (`state_dict.bin`, `compression_state_dict.bin`) | generation |
| MusicGen-melody-large (3.3 B) | Hugging Face `facebook/musicgen-melody-large` | the larger-model check |
| T5-base | Hugging Face `t5-base` @ `a9723ea` | text conditioning (inside MusicGen) |
| HT-Demucs | via the `demucs` package (`htdemucs`) | melody stems, in conditioning and in the adherence measure |
| VGGish | `harritaylor/torchvggish` @ `f3f9096` (cloned by `prepare_data.sh`) | Fréchet audio distance |
| LAION-CLAP | Hugging Face `laion/larger_clap_music_and_speech` @ `195c3a3` | CLAP distances, text match |
| Audiobox-Aesthetics | Hugging Face `facebook/audiobox-aesthetics` @ `9b1dd8e` | production quality score |
| SongEval + MuQ | toolkit checkpoint `ckpt/model.safetensors`; Hugging Face `OpenMuQ/MuQ-large-msd-iter` | per-clip song aesthetics |
| CREPE (full) | bundled with `torchcrepe` 0.0.24 | pitch track for timing and note accuracy |

## 2. Data

```bash
bash src/scripts/download_data.sh   # dataset/POP909 (73 MB), dataset/SongDescriber (3.2 GB)
bash src/scripts/prepare_data.sh    # outputs/manifests/*.jsonl and the reference-set features (needs one GPU)
```

- **POP909** — `github.com/music-x-lab/POP909-Dataset` @ `d83e6ed` (MIT). 909 pop songs as MIDI with `MELODY`,
  `BRIDGE` and `PIANO` tracks. One 10 s excerpt of the melody per song (the window with the largest melody
  coverage); its notes are rendered as sine tones and passed through MusicGen's own `ChromaExtractor` to give the
  one-hot chromagram that conditions the model.
- **Song Describer Dataset** — 706 CC-licensed 2-minute recordings with 1 106 captions; Hugging Face mirror
  `seungheondoh/eval-song_describer` @ `696317b` (the official Zenodo record holds the same files). Three roles:
  the real-music reference of the Fréchet distances (7 661 ten-second segments), the pool of text prompts for the
  POP909 melodies, and a second benchmark with real-audio melodies (excerpt chromagram via demucs + caption).

`prepare_data.sh` writes the evaluation protocol to `outputs/manifests/`:

| manifest | clips | role |
|---|---|---|
| `pop909_explore` | 50 | development set: every design decision and hyper-parameter |
| `pop909_final` | 859 | held-out set: the constant scales and the rules the development converged on |
| `sdd_explore` / `sdd_final` | 50 / 656 | the same split for the real-audio benchmark |
| `sdd_reference` | 7 661 segments | reference set of the Fréchet distances |

Every clip carries its prompt, its target chromagram and a batch id. Batches contain prompts of equal token
length (no padding in the text prefix), and every batch is seeded on its own, so all methods generate the same
batches with the same random numbers.

## 3. Generate one clip

```bash
source src/scripts/env.sh
"${PY[@]}" -m generate --text "warm lo-fi piano" --set duration=10 --out base.flac                 # MusicGen as released
"${PY[@]}" -m generate --method hold --text "pop ballad with piano" --melody tune.wav \
                       --set duration=10 --out hold.flac                                           # promotion hold
"${PY[@]}" -m generate --method dual_hold --text "pop ballad with piano" --melody tune.wav \
                       --set duration=10 lam_text=3 lam_melody=2 --out dual_hold.flac              # ... with separate scales
```

`--set name=value` overrides a hyper-parameter. The names are defined in `src/common/methods.py`:

| method | file | formula | hyper-parameters |
|---|---|---|---|
| `vanilla` | `infer_base.py` | Eq. (1) as upstream computes it | `cfg_coef` |
| `static` | `infer_static_cfg.py` | `log p~ = log p_u + λ·d_t` | `cfg_coef` |
| `dual` | `infer_dual_cfg.py` | `log p~ = log p_0 + λ_text·d_text + λ_melody·d_melody` (three forward passes) | `lam_text`, `lam_melody` |
| `adaptive` | `infer_adaptive_cfg.py` | `λ_t = 1 + (λ_max − 1)·min(1, s_t/τ)` | `lambda_max`, `tau` |
| `hold` | `infer_hold_cfg.py` | `log p~ = log p_c + (λ_t − 1)·max(d_t, 0) + (λ − 1)·min(d_t, 0)`, `λ_t = λ_hold` while the melody changes within `hold` s (at most `share` of the ending note) | `cfg_coef`, `hold`, `share`, `lam_hold` |
| `dual_hold` | `infer_dual_hold_cfg.py` | the same on the melody term of `dual` | `lam_text`, `lam_melody`, `hold`, `share`, `lam_hold` |
| others | `exploration/infer_*.py` | the rules of the development: reversed rule, windows, per-candidate rules, … | |

## 4. Reproduce the results

Runs live in `outputs/runs/<benchmark>/<method>/<hyper-parameters>/seed0/` (tokens, traces, audio, cached
features). Every script skips the runs that are finished and resumes interrupted ones.

```bash
bash src/scripts/exploration/01_static_cfg.sh        # joint-scale sweep on the 50 development melodies
bash src/scripts/exploration/07_static_tradeoff.sh   # metric checks, alignment probe, separate text / melody scales
bash src/scripts/exploration/08_local_scale.sh       # the local-scale study: every rule, both development benchmarks
bash src/scripts/run_final.sh all                    # the held-out check: 859 POP909 and 656 real-audio melodies
bash src/scripts/run_large_model.sh                  # the larger model: development melodies and the held-out sets
bash src/scripts/make_figures.sh                     # metrics, docs/figures/*.png and outputs/metrics/report.md
```

Single steps on finished runs:

```bash
"${PY[@]}" -m eval.runner --verify outputs/runs/pop909_final/static/cfg_coef=3/seed0    # regenerate a batch: identical tokens?
"${PY[@]}" -m eval.metrics pop909_final --seeds 0                       # outputs/metrics/pop909_final.csv + paired bootstrap replicates
"${PY[@]}" -m eval.metrics pop909_final --seeds 0,1 --name pop909_final_2seeds   # the runs that have two seeds, pooled
"${PY[@]}" -m eval.compare pop909_final --ref static/cfg_coef=3         # every run against the static curve, and against one run
"${PY[@]}" -m eval.report                                               # the tables of the write-up, as markdown
"${PY[@]}" -m eval.evidence_analysis alignment                          # which melody / audio alignment the model expects
```

## 5. The evaluation code

| file in `src/eval/` | role |
|---|---|
| `data_pop909.py`, `data_songdescriber.py`, `prepare_data.py` | the two benchmarks: excerpts, prompts, target chromagrams, splits, batches |
| `runner.py`, `run_pop909.py`, `run_songdescriber.py` | generation of runs on the GPUs |
| `tracing.py` | records evidence, applied scale, entropy and the sampled token's evidence, without touching the rule |
| `features.py` | per-clip features of the generated audio: stems and chromagrams, pitch track, VGGish, CLAP, AudioBox, SongEval |
| `metrics.py`, `stats.py` | **metric definitions** and their computation per run; Fréchet distance, paired bootstrap |
| `compare.py` | a run against the curve of constant scales: quality gained at matched adherence, in both readings |
| `report.py`, `plot_figures.py`, `plotting.py` | tables and figures of the write-up |
| `evidence_analysis.py`, `timing_analysis.py`, `frontier.py`, `plot_figures_log.py` | the evidence on real music and the alignment probe; analyses and figures of the earlier log pages |

Measures (defined in `src/eval/metrics.py`): melody adherence frame-exact and with a constant offset removed,
on the separated melody and on the full mix (the latter is the measure of the MusicGen paper); pitch-only
adherence away from note changes; melody timing and note accuracy from the pitch track; Fréchet audio
distance on VGGish embeddings (settings of `audioldm_eval`); AudioBox production quality and SongEval per
clip; the CLAP text–audio score. Comparisons between runs are paired over clips, with 95 % bootstrap intervals.

## 6. Notes

- **Compute.** About 1 s of GPU time per 10 s clip on an idle card (1.5 s with three forward passes). A worker
  needs about 14 GB of GPU memory for batches of up to 16 clips. On a shared machine the runner prefers idle
  GPUs, never claims more than 60 % of a card's free memory and waits when a card is tight
  (`src/common/gpu.py`); `ACFG_WORKERS_PER_GPU=3` starts several workers per card.
- **Determinism.** With the same batches and seeds a run is reproduced exactly (`eval.runner --verify`), also
  under load and across cards. `infer_hold_cfg.py` and `infer_dual_hold_cfg.py` produce the same tokens as the
  scheduled diagnostics of the development (`splitscheduled`, `dualhold` with `cwindow` schedules), with and
  without the limit on the share; `tests/test_guidance.py` checks it. The joint-scale sweep of the development set was generated in
  batches of 25 clips and everything later in batches of 13, so those two groups are compared as independent
  samples of the same clips.
- **Sample sizes.** Decisions of the development rest on paired per-clip measures of 50 clips. A Fréchet
  distance on 50 clips is biased upwards by about 1.0 and only ranks large differences; FAD statements come
  from the held-out sets.
- **Earlier phase.** `docs/exploration/00` – `06` log a first phase that used a modified unconditional branch
  ("zero null") and a delayed melody input. Neither is part of this study; `docs/exploration/README.md` says
  what changed.
