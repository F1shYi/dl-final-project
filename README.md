# Token-level classifier-free guidance for melody-conditioned music generation

A training-free study of the guidance scale in MusicGen-melody (Meta's audiocraft). The project proposal
(`docs/Project_Proposal.pdf`) asks: can a guidance scale that adapts to the evidence at each token do better than
one constant scale λ?

**Start with [`docs/final_method.md`](docs/final_method.md)**: a self-contained write-up of the motivation, the
hypothesis, the method, the results and the conclusion.

## Result in brief

- A constant guidance scale makes MusicGen play a time-aligned melody early: 80 ms without guidance, 200 ms at
  the default λ = 3.
- A scale that grows with the evidence, as proposed, behaves like the constant scale. Holding guidance back
  where the evidence is high is what changes the outcome. **Clipped CFG** does this per candidate token,
  `log p~(a) = log p_c(a) + (λ − 1)·min(d_t(a), clip)`, a one-line change of CFG.
- Two fixes that need no adaptive scale came out of the same analysis: an unconditional branch that matches
  training (*zero null*) and giving the model the melody one frame late (*melody delay*).

859 held-out POP909 melodies, λ = 3 in every row:

| configuration | melody adherence (stems) | chroma similarity (full mix) | melody timing | FAD (lower is better) | text match |
|---|---|---|---|---|---|
| MusicGen as released | 0.808 | 0.795 | 200 ms early | 3.42 | 0.383 |
| zero null | 0.809 | 0.771 | 200 ms early | 2.68 | 0.380 |
| zero null + clipped CFG | 0.859 | 0.777 | 140 ms early | 2.36 | 0.371 |
| zero null + melody delay | **0.957** | **0.909** | 70 ms early | 2.62 | 0.377 |
| zero null + melody delay + clipped CFG | 0.951 | 0.858 | 20 ms early | **2.39** | 0.368 |

At the same λ, clipped CFG improves the timing of the melody and the FAD over static CFG. The largest gain in
adherence comes from the melody delay; with the delay in place, clipping lowers the FAD further but makes the
melody less prominent in the full mix. Both delayed settings cost a little note accuracy, production-quality
score and text match against MusicGen as released. The same pattern holds for 656 real-audio melodies and for
`musicgen-melody-large`.

![adherence against audio quality](docs/figures/pop909_final_frontier_final.png)

## Repository layout

```
docs/
  Project_Proposal.pdf      the proposal
  final_method.md           the write-up (self-contained)
  figures/                  figures of the write-up
  exploration/              log of the development phase, one page per tested variant
dataset/                    POP909, SongDescriber                      (created by download_data.sh)
outputs/                    manifests, runs, features, metrics         (created by the scripts)
requirements.txt            pinned Python environment
src/
  musicgen/                 clone of facebookresearch/audiocraft @ 896ec7c, never edited
  infer_base.py             vanilla MusicGen inference in one file; identical tokens to upstream
  infer_static_cfg.py       static CFG, Eq. (1): the baseline of every comparison
  infer_adaptive_cfg.py     the proposal: the scale grows with the evidence of the step
  infer_capped_cfg.py       the same rule reversed: the scale shrinks with the evidence
  infer_clipped_cfg.py      clipped CFG: the evidence of every candidate token is bounded
  infer_zero_null_cfg.py    zero null   (combines with any rule)
  infer_melody_delay.py     melody delay (combines with any rule)
  generate.py               command line: one clip with any method
  common/                   method registry, audio I/O, seeding, GPU selection, provenance
  eval/                     datasets, generation runner, metrics, analyses, figures
  exploration/              diagnostic rules used only in docs/exploration
  scripts/                  bash entry points; scripts/exploration/ mirrors docs/exploration/
  tests/                    parity with upstream, formulas of the rules, trace bookkeeping
```

Each `infer_*.py` holds one method and nothing else. A guidance rule subclasses `MusicGenInference` and
overrides `guide()`, the function that implements Eq. (1) of the proposal;
`diff src/infer_static_cfg.py src/infer_clipped_cfg.py` is the whole method. Recording what a rule did during
generation (evidence, applied scale) is done from outside, in `src/eval/tracing.py`.

## 1. Environment

Tested on Linux x86-64 with NVIDIA GPUs that need a recent PyTorch (CUDA 13 build). Everything heavy — the
conda distribution, the environment and all caches (pip, Hugging Face, torch hub) — is placed under
`/opt/dlami/nvme/lynn`; set `ACFG_HOME` before running the scripts to use another location.

```bash
bash src/scripts/setup_env.sh    # Miniforge -> env "acfg" (Python 3.12, ffmpeg) -> pinned pip packages -> audiocraft clone
bash src/scripts/check_env.sh    # prints versions, checks the GPU and that the clone is untouched
bash src/scripts/run_tests.sh    # 27 checks: parity with upstream MusicGen, rules, mixins, traces (downloads the model)
```

`setup_env.sh` does the following:

1. installs Miniforge into `$ACFG_HOME/miniforge3` (batch mode: no `conda init`, no change to shell profiles);
2. creates the env `acfg` with Python 3.12 and ffmpeg from conda-forge;
3. installs `requirements.txt` — torch 2.14.1+cu130, torchaudio 2.11.0+cu130, numpy 1.26.4, transformers 4.57.6,
   demucs 4.1.0 and the evaluation packages — plus xformers 0.0.36 / mslk 1.4.0+cu130 without dependency
   resolution (audiocraft imports xformers but runs its attention through PyTorch);
4. clones `https://github.com/facebookresearch/audiocraft` into `src/musicgen` at commit
   `896ec7c47f5e5d1e5aa1e4b260c4405328bf009d`;
5. registers `src/` and `src/musicgen/` in the env through a `.pth` file.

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
| `pop909_final` | 859 | test set: generated once with the settings fixed beforehand |
| `sdd_explore` / `sdd_final` | 50 / 656 | the same split for the real-audio benchmark |
| `sdd_reference` | 7 661 segments | reference set of the Fréchet distances |

Every clip carries its prompt, its target chromagram and a batch id. Batches contain prompts of equal token
length (no padding in the text prefix), and every batch is seeded on its own, so all methods generate the same
batches with the same random numbers.

## 3. Generate one clip

```bash
source src/scripts/env.sh
"${PY[@]}" -m generate --text "warm lo-fi piano" --set duration=10 --out base.flac                    # MusicGen as released
"${PY[@]}" -m generate --method static+zn+delay  --text "pop ballad with piano" --melody tune.wav \
                       --set duration=10 --out static.flac                                            # highest melody adherence
"${PY[@]}" -m generate --method clipped+zn+delay --text "pop ballad with piano" --melody tune.wav \
                       --set duration=10 --out clipped.flac                                           # lowest FAD
```

A method name is a guidance rule, optionally followed by `+zn` (zero null) and `+delay` (melody delay);
`--set name=value` overrides a hyper-parameter. The names are defined in `src/common/methods.py`:

| rule | file | formula | hyper-parameters |
|---|---|---|---|
| `vanilla` | `infer_base.py` | Eq. (1) as upstream computes it | `cfg_coef` |
| `static` | `infer_static_cfg.py` | `log p~ = log p_u + λ·d_t` | `cfg_coef` |
| `adaptive` | `infer_adaptive_cfg.py` | `λ_t = 1 + (λ_max − 1)·min(1, s_t/τ)` | `lambda_max`, `tau` |
| `capped` | `infer_capped_cfg.py` | `λ_t = λ_max − (λ_max − 1)·min(1, s_t/τ)` | `lambda_max`, `tau` |
| `clipped` | `infer_clipped_cfg.py` | `log p~ = log p_c + (λ − 1)·min(d_t, clip)` | `cfg_coef`, `clip` |
| `dual`, `gated`, `scheduled` | `exploration/infer_*.py` | diagnostics of the development phase | |

## 4. Reproduce the results

Runs live in `outputs/runs/<benchmark>/<method>/<hyper-parameters>/seed0/` (tokens, traces, audio, cached
features). Every script skips the runs that are finished and resumes interrupted ones.

```bash
bash src/scripts/run_final.sh all       # the test sets: 19 runs on 859 POP909 melodies, 10 on 656 real-audio melodies
bash src/scripts/run_large_model.sh     # the same comparison with musicgen-melody-large on the 50 development melodies
bash src/scripts/make_figures.sh        # docs/figures/*.png and outputs/metrics/*_report.md (all tables of the write-up)
```

Checks and single steps on finished runs:

```bash
"${PY[@]}" -m eval.runner --verify outputs/runs/pop909_final/clipped+zn/cfg_coef=3,clip=0.25/seed0   # regenerate a batch: identical tokens?
"${PY[@]}" -m eval.metrics pop909_final --seeds 0             # outputs/metrics/pop909_final.csv + paired bootstrap replicates
"${PY[@]}" -m eval.report pop909_final                        # the result table and every paired comparison, as markdown
"${PY[@]}" -m eval.frontier pop909_final --baseline static+zn # adherence at matched FAD against the static curve
"${PY[@]}" -m eval.timing_analysis --calibrate pop909_final   # the timing measurement on the melodies themselves (reads -10 ms)
```

The development phase (50 clips; `docs/exploration/`) has one script per page:

```bash
bash src/scripts/exploration/00_evidence_diagnostics.sh    # what the evidence looks like; the three unconditional branches
bash src/scripts/exploration/01_static_cfg.sh              # sweep of a constant scale
bash src/scripts/exploration/02_knockouts.sh               # guide only high- or only low-evidence tokens
bash src/scripts/exploration/03_dual_cfg.sh                # separate scales for text and melody
bash src/scripts/exploration/04_adaptive_cfg.sh            # the proposal's rule and its shuffled control
bash src/scripts/exploration/05_anticipation_fixes.sh      # reversed rule, clipped CFG, melody-aware schedule, delay
```

## 5. The evaluation code

| file in `src/eval/` | role |
|---|---|
| `data_pop909.py`, `data_songdescriber.py`, `prepare_data.py` | the two benchmarks: excerpts, prompts, target chromagrams, splits, batches |
| `runner.py`, `run_pop909.py`, `run_songdescriber.py` | generation of runs on the GPUs; `--melody-delay` gives the melody late |
| `tracing.py` | records the evidence and the applied scale of every sampled token, without touching the rule |
| `features.py` | per-clip features of the generated audio: stems and chromagrams, pitch track, VGGish, CLAP, aesthetics |
| `metrics.py`, `stats.py` | **metric definitions** and their computation per run; Fréchet distance, paired bootstrap |
| `report.py`, `plot_figures.py`, `plotting.py` | tables and figures of the write-up |
| `timing_analysis.py`, `evidence_analysis.py`, `frontier.py` | when the notes change; the evidence on real music and around note changes; comparison at matched quality |

Measures (defined in `src/eval/metrics.py`): melody adherence on the stems (primary) and with a ±128 ms
tolerance, chroma similarity of the full mix (the measure of the MusicGen paper), melody timing and note
accuracy from the pitch track, Fréchet audio distance on VGGish embeddings (settings of `audioldm_eval`) and
on CLAP embeddings, the Audiobox production-quality score and the CLAP text–audio score. Comparisons between
runs are paired over clips, with 95 % bootstrap intervals.

## 6. Notes

- **Compute.** About 1 s of GPU time per 10 s clip on an idle card. A worker needs about 13 GB of GPU memory for
  batches of up to 16 clips. On a shared machine the runner prefers idle GPUs, never claims more than 60 % of a
  card's free memory and waits when a card is tight (`src/common/gpu.py`).
- **Determinism.** With the same batches and seeds a run is reproduced exactly (`eval.runner --verify`). The
  first development runs (static sweeps, knock-outs, dual CFG, the proposal) were generated in batches of 25
  clips and the later ones in batches of 13, so regenerating those early runs gives statistically equivalent
  rather than identical clips. All test-set runs reproduce exactly.
- **The melody delay in the evaluation.** `--melody-delay S` delays the symbolic melody before it is rendered
  (any delay; used for all reported runs). The `+delay` mixin shifts the chromagram by whole frames for any
  input; for 0.128 s the two give the same chromagram in 99.9 % of the frames and the same metrics within
  their intervals on the development set.
- **Sample sizes.** Fréchet distances on 50 clips are biased upwards and noisy, so decisions in the development
  phase rest on paired per-clip differences. The numbers quoted as results come from the test sets.
