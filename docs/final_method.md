# Token-level classifier-free guidance for melody-conditioned MusicGen

This document is self-contained. It states why the project was done, what was hypothesised, what was
implemented, what the experiments show and what follows from them. How to rerun everything is in the
[README](../README.md).

## Summary

**Question.** MusicGen-melody generates music from a text and a melody. At every sampling step it uses
classifier-free guidance (CFG) with one constant scale λ to enforce both. The project proposal
([`Project_Proposal.pdf`](Project_Proposal.pdf)) asks whether a scale that adapts to the *evidence* at each
token can do better than the best constant scale: more melody adherence at equal audio quality.

**Findings.**

1. **A constant scale plays the right notes too early.** The generated melody runs ahead of the melody it is
   conditioned on: by 80 ms without guidance and by 200 ms at MusicGen's default λ = 3.
2. **The direction of the adaptation matters.** A scale that grows with the evidence, as proposed, gives the
   same result as the constant scale. The same rule with its direction reversed halves the early start.
3. **Clipped CFG**, the method developed here, applies that reversed idea to every candidate token: the
   evidence of a token is bounded before it is scaled, a one-line change of CFG. Against constant-scale CFG
   at the same λ it puts the melody 60 ms closer to its target time and lowers the Fréchet audio distance
   (FAD) by 0.32, at a small cost in text match.
4. **Two fixes that need no adaptation came out of the same analysis:** an unconditional branch that matches
   training (*zero null*) and giving the model the melody one frame late (*melody delay*). The delay is the
   largest single gain in melody adherence.
5. **With the delay in place, clipping is a trade-off, not a free gain:** it keeps the adherence measured on
   the melody stems and lowers the FAD further, but the melody is less prominent in the full mix.

Test set, 859 melodies, λ = 3 in every row (all terms are defined in Sections 1 and 4):

| configuration | melody adherence (stems) | chroma similarity (full mix) | melody timing | FAD (lower is better) | text match |
|---|---|---|---|---|---|
| MusicGen as released | 0.808 | 0.795 | 200 ms early | 3.42 | 0.383 |
| zero null | 0.809 | 0.771 | 200 ms early | 2.68 | 0.380 |
| zero null + clipped CFG | 0.859 | 0.777 | 140 ms early | 2.36 | 0.371 |
| zero null + melody delay | **0.957** | **0.909** | 70 ms early | 2.62 | 0.377 |
| zero null + melody delay + clipped CFG | 0.951 | 0.858 | 20 ms early | **2.39** | 0.368 |

Both of the last two rows improve on MusicGen as released in melody adherence, on both measures, and in FAD,
at a small cost in note accuracy, production-quality score and text match (Section 6). Static CFG with the two
fixes is the choice where melody adherence matters most; adding the clip is the choice where the FAD matters
most.

## 1. Motivation

### 1.1 How MusicGen-melody is guided

MusicGen represents audio as discrete tokens: four parallel streams (codebooks) at 50 frames per second, each
token one of 2048 candidates. A transformer predicts the next token of every stream from the tokens so far and
from the condition `c`: a text and a melody. The melody is a *chromagram*, one of twelve pitch classes (C, C♯,
… B) every 128 ms. It is time-aligned: frame *f* says which note should sound at *f* × 128 ms.

At every step the model computes two distributions over the candidates, `p_c` with the condition and `p_u`
without it, and samples from their extrapolation (Eq. 1 of the proposal):

```
log p~(a) = log p_u(a) + λ · d_t(a),        d_t(a) = log p_c(a) − log p_u(a)                    (Eq. 1)
```

- `λ` is the **guidance scale**. λ = 1 samples from `p_c` (no guidance); MusicGen's default is λ = 3.
- `d_t(a)` is the **evidence** of candidate `a`, in nats: how much more likely the condition makes it. It is
  positive for candidates the condition favours and negative for those it disfavours.
- `s_t = Σ_a p_c(a)·d_t(a) = KL(p_c ‖ p_u)` is the **evidence of the step**: the average of `d_t` under `p_c`.

Writing Eq. (1) as `log p~(a) = log p_c(a) + (λ − 1)·d_t(a)` shows what guidance does: it starts from the
conditional model, *promotes* every candidate with positive evidence and *suppresses* every candidate with
negative evidence, each in proportion to its evidence.

### 1.2 The proposal

The proposal observes that a constant λ scales all evidence alike although the evidence is of three kinds: at
note onsets it is large on the tokens of the new pitch and should be amplified; during sustained notes it is
small; and on tokens that both distributions consider nearly impossible it is *noise*, yet can be as large as
genuine evidence and be lifted into the sampled set. It proposes a scale per sampled token that grows with the
evidence of the step,

```
λ_t = 1 + (λ_max − 1) · min(1, s_t / τ)
```

so that guidance is off where the two predictions agree and reaches λ_max once `s_t` exceeds a threshold τ. The
question it poses: does such a scale outperform the best constant λ on melody adherence at equal audio quality?

### 1.3 What a constant scale actually does

Before testing the proposed rule, the behaviour of the constant scale was measured. Three observations shaped
everything that follows. Numbers are from the 859 test melodies unless stated; the measures are defined in
Section 4.

**Observation 1 — guidance makes the melody early.**

![static sweep](figures/pop909_final_static_sweep.png)

Raising λ improves *which* notes are played: the note accuracy rises from 0.665 without guidance to 0.819 at
λ = 3, and the production quality and text match rise with it. But the melody adherence, which also asks that
the notes sound *when* the melody has them, falls from 0.888 to 0.808. The timing panel shows why: the
generated melody is 80 ms early without guidance, 150 ms at λ = 1.5, 200 ms at λ = 3 and 220 ms at λ = 6. If a
shift of one frame is tolerated (last panel), adherence peaks at λ = 1.5 instead of λ = 1.

![anticipation](figures/pop909_final_anticipation.png)

Around the 7 860 note changes of the test melodies, the generated melody is already on the new note 100 ms
before the change in 26 % of the cases without guidance and in 79 % at λ = 3. The measurement has its zero where
it should: the conditioning melodies themselves, passed through the same measurement, read 10 ms early and 0 %.

*Why this happens.* Shortly before a note change, starting the next note already has a small probability under
the conditional model and practically none under the unconditional one, while holding the current note is
likely under both. The early start therefore has a large evidence `d_t`, and Eq. (1) multiplies it by λ. A
candidate with 2 % conditional and 0.2 % unconditional probability is sampled 68 % of the time at λ = 3.
Guidance turns the small timing uncertainty of the conditional model into a systematic early start.

**Observation 2 — the effect of guidance sits on the high-evidence tokens.** The change a constant scale makes
to a distribution grows with the evidence of the step: on real music, the half of the tokens with the lower
evidence receives only 4 % (first codebook) to 29 % (last codebook) of it. An experiment on 50 development
melodies makes this concrete. If only the 10 % of sampled tokens with the highest step evidence are guided
with λ = 3 and all others are sampled without guidance, the result is that of guiding everything (adherence
0.788 against 0.797, the same 190 ms early). If everything *except* the top quarter is guided, the melody
stays close to the timing of the unguided model (100 ms early against 80 ms) and the notes still improve
(note accuracy 0.724 against 0.665).

![evidence](figures/pop909_final_evidence.png)

The proposal's premises were checked as well. The evidence does rise at note changes (right panel): within
120 ms after a change it is 2.9 times its value elsewhere in the first codebook (1.6 to 2.4 times in the
others); under guidance the rise comes about 200 ms before the change, because the generated melody is early.
The evidence is also four times larger in the first second of a clip than in the last (left panel). Tail noise
is amplified by a constant scale: the share of first-codebook samples that land on a token both models gave
less than 10⁻⁴ is 1.5 % at λ = 3 and 12 % at λ = 8. But 70 to 83 % of that share is on the high-evidence half
of the steps, where a scale that grows with the evidence is largest.

**Observation 3 — the unconditional branch of the released inference code is not the trained one.** In
training, a dropped melody was a row of zeros. Through MusicGen's public inference path the unconditional
branch instead receives a chromagram that says *C* in every frame. That branch is a worse model of real music
(by 0.023 nats per token on 261 real excerpts), and guiding against it pushes the output away from the note C:
at λ = 3 the adherence on frames whose target is C is 0.769, against 0.812 for the other eleven pitch classes.

## 2. Hypothesis

**The proposal's hypothesis.** High evidence marks the tokens that guidance should amplify, so the scale should
grow with the evidence of the step. Expected: more melody adherence at equal audio quality than any constant λ.

**The hypothesis of this project.** The observations point the other way. Guidance does two things to a
distribution: it suppresses candidates the condition disfavours and promotes candidates it favours. Its
benefits — the right notes, the text, the production quality — need the suppression. Its harms — the early
melody and the tail noise — come from promoting candidates whose evidence is large, without bound. Therefore:

> Guidance should be held back where the evidence is high. Specifically, the promotion of each candidate token
> should be bounded, and the suppression kept.

This gives predictions that can fail:

| | prediction |
|---|---|
| P1 | A scale that grows with the step evidence behaves like the constant scale; the same rule with the direction reversed makes the melody less early. |
| P2 | Bounding the evidence per candidate token (clipped CFG) makes the melody less early and lowers the FAD at the same λ. |
| P3 | Because suppression is kept, clipped CFG retains note accuracy and text match better than lowering the scale of whole steps does. |
| P4 | With clipped CFG the tail noise no longer grows with λ, and neither does the FAD. |

Two corollaries need no adaptive scale: **C1** — the unconditional branch should be the one the model was
trained with; **C2** — an early start that is systematic can be cancelled by giving the model the melody late.

## 3. Method

The method has three independent parts. Each is a few lines that change the sampling loop or its inputs;
nothing is trained, and the cost per step is that of ordinary CFG (two forward passes).

### 3.1 Clipped CFG

The evidence of every candidate token is bounded from above before it is scaled:

```
log p~(a) = log p_c(a) + (λ − 1) · min(d_t(a), clip)
```

Candidates the condition disfavours (`d_t < 0`) are suppressed exactly as in CFG. Candidates it favours are
promoted by at most `(λ − 1)·clip` nats. Equivalently, every candidate has its own scale, and it shrinks with
the candidate's evidence:

```
λ_t(a) = λ                                      if d_t(a) ≤ 0
λ_t(a) = 1 + (λ − 1) · min(1, clip / d_t(a))    if d_t(a) > 0
```

`clip = ∞` is static CFG. With `clip = 0` no candidate is ever lifted above its conditional probability. The
candidate of Section 1.3 with 2 % conditional and 0.2 % unconditional probability, sampled 68 % of the time
under static λ = 3, is sampled 3.4 % of the time with `clip = 0.25` and 2.1 % with `clip = 0`.

The implementation, [`src/infer_clipped_cfg.py`](../src/infer_clipped_cfg.py), overrides the one method of the
sampler that implements Eq. (1); only its last line differs from static CFG:

```python
class ClippedCFG(MusicGenInference):
    clip = 0.25  # upper bound on the evidence d_t(a) of a token, in nats

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        return logp_c + (self.cfg_coef - 1) * d.clamp(max=self.clip)  # log p~ = log p_c + (lambda - 1) min(d_t, clip)
```

*Choice of `clip`.* On the 50 development melodies at λ = 3, a clip of 1 nat or more changes little (melody
180–190 ms early). Below that, the melody moves towards its target time as the clip tightens: 150 ms early at
0.5, 140 ms at 0.25 and 110 ms at 0. Two values were carried to the test set: `clip = 0.25`, which keeps the
text match and note accuracy of static CFG, and `clip = 0`, which gives the best timing.

*Difference from the proposed rule.*

| | the proposal | clipped CFG |
|---|---|---|
| direction | more scale where the evidence is high | less scale where the evidence is high |
| granularity | one scale for all candidates of a step | one scale per candidate token |
| statistic | evidence of the step, `s_t` | evidence of the candidate, `d_t(a)` |
| symmetry | promotion and suppression scaled together | only promotion is bounded |
| parameters | λ_max, τ | λ, clip |

### 3.2 Zero null

The melody input of the unconditional branch is set to zero, as it was in training
([`src/infer_zero_null_cfg.py`](../src/infer_zero_null_cfg.py)):

```python
class ZeroNull:
    def build_conditions(self, texts, melody_wavs=None, melody_sr=None, chroma=None):
        cond = super().build_conditions(texts, melody_wavs, melody_sr, chroma)
        cond["self_wav"][0][len(texts):] = 0  # rows [conditional | unconditional]: no melody in the unconditional rows
        return cond
```

### 3.3 Melody delay

The melody is given to the model one chromagram frame (0.128 s) late; the first frame is held
([`src/infer_melody_delay.py`](../src/infer_melody_delay.py)). The adherence is still measured against the
original melody.

```python
class MelodyDelay:
    melody_delay = 0.128  # seconds (one chroma frame)

    def build_conditions(self, texts, melody_wavs=None, melody_sr=None, chroma=None):
        cond = super().build_conditions(texts, melody_wavs, melody_sr, chroma)
        extractor = self.lm.condition_provider.conditioners["self_wav"].chroma
        frames = round(self.melody_delay * extractor.sample_rate / extractor.winhop)
        melody = cond["self_wav"][0][:len(texts)]  # rows [conditional | unconditional]: the conditional melody
        held, rest = melody[:, :1].expand(-1, frames, -1), melody[:, :melody.shape[1] - frames]
        melody.copy_(torch.cat([held, rest], dim=1))  # frame f now holds the melody of frame f - frames
        return cond
```

*Choice of the delay.* On the development melodies with static λ = 3, a delay of 0.064 s gives an adherence of
0.869, 0.128 s gives 0.959 and 0.192 s gives 0.900. Without guidance a delay only lowers the adherence
(0.869 at 0.064 s against 0.877): it is the guided model that is early by a constant amount.

### 3.4 Using the parts

The two condition changes are mixins that combine with any guidance rule. Methods are named by their parts:

```bash
source src/scripts/env.sh
"${PY[@]}" -m generate --method static+zn+delay  --text "pop ballad with piano" --melody tune.wav --out a.flac
"${PY[@]}" -m generate --method clipped+zn+delay --text "pop ballad with piano" --melody tune.wav --out b.flac
```

## 4. Experimental setup

**Model.** `facebook/musicgen-melody` (1.5 B parameters) with its default sampling (temperature 1, top-250),
10 s per clip. The inference loop was re-implemented in one file, [`src/infer_base.py`](../src/infer_base.py),
and produces the same tokens as Meta's code for the same seed; every method overrides one function of it.

**Data.**

| benchmark | melody | text | clips |
|---|---|---|---|
| POP909 | the melody track of 909 pop songs (MIDI); one 10 s excerpt per song, rendered and converted to a chromagram | a caption drawn from the Song Describer dataset | 50 development + 859 test |
| Song Describer | 10 s of a real recording; the chromagram MusicGen itself extracts from it | the caption of that recording | 50 development + 656 test |

POP909 has the notes of every melody, which makes timing measurable. Song Describer checks the same findings
with real-audio melodies. All design decisions and all hyper-parameters (the clip, the delay, τ) were made on
the development clips. The test clips were generated once, with the settings and the comparisons to be made
written down beforehand, except for the reversed rule of Section 5.1, which was added afterwards with its
setting taken from the development clips. Every method generates the same clips with the same random numbers;
one seed.

**Methods compared.**

| name | definition |
|---|---|
| no guidance | λ = 1 |
| MusicGen as released | Eq. (1), constant λ, the unconditional branch of the public inference code |
| static CFG | Eq. (1), constant λ, zero null |
| the proposal's rule | `λ_t = 1 + (λ_max − 1)·min(1, s_t/τ)`, λ_max = 3, τ at the 75th percentile of the step evidence of each codebook |
| the reversed rule | `λ_t = λ_max − (λ_max − 1)·min(1, s_t/τ)`, λ_max = 3, τ at the 90th percentile |
| clipped CFG | Section 3.1, λ = 3 (and 6), clip = 0.25 or 0 |
| + melody delay | Section 3.3, 0.128 s |

**Measures.**

| measure | meaning |
|---|---|
| melody adherence (stems) | The melody is extracted from the generated audio exactly as MusicGen extracts a melody condition (source separation into vocals + other, then a chromagram). Share of melody frames (128 ms) whose pitch class equals the target. Sensitive to both the notes and their timing. Primary adherence measure. |
| chroma similarity (full mix) | The measure of the MusicGen paper and of the proposal: the chromagram of the whole generated audio compared frame by frame with the reference chromagram. It also requires the melody to dominate the accompaniment. |
| melody timing | The time shift of the generated pitch track (10 ms resolution) that matches the target notes best; "early" means the generated notes come before the target. Zero point checked on the conditioning melodies: 10 ms. |
| note accuracy | Pitch-class accuracy of the generated pitch track after removing that shift: are the right notes played, whenever they come. |
| FAD | Fréchet audio distance to 7 661 real-music segments on VGGish embeddings; lower is better. FAD (CLAP) is the same on CLAP embeddings. |
| production quality | Audiobox-Aesthetics score. |
| text match | CLAP similarity between the text prompt and the generated audio. |

Adherence measures and note accuracy are fractions between 0 and 1; a "point" is 0.01. Differences between
methods are paired over the clips and given with 95 % bootstrap intervals in parentheses.

## 5. Results

### 5.1 The direction of an evidence-driven scale (P1)

The proposal's rule and its mirror image use the same statistic `s_t`, the same λ_max = 3 and about the same
average scale. They differ in where the scale is spent (test set, zero null):

| rule | average scale | melody adherence (stems) | chroma similarity (full mix) | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|---|
| static λ = 3 | 3.00 | 0.809 | 0.771 | 200 ms early | 0.794 | 2.68 | 0.380 |
| static λ = 2 | 2.00 | 0.826 | 0.778 | 170 ms early | 0.785 | 2.55 | 0.368 |
| scale grows with the evidence (the proposal) | 2.14 | 0.808 | 0.768 | 200 ms early | 0.787 | 2.65 | 0.374 |
| scale shrinks with the evidence (reversed) | 2.01 | 0.886 | 0.780 | 100 ms early | 0.725 | 2.40 | 0.338 |

![direction](figures/pop909_final_frontier_direction.png)

- **Growing with the evidence** reproduces static CFG at λ_max with an average scale of 2.1 instead of 3:
  adherence −0.001 (−0.004 … +0.001), FAD −0.03 (−0.09 … +0.04), identical timing. On the development melodies
  the same held for τ at the 95th percentile, for λ_max = 6 and for one τ shared by all codebooks, and
  shuffling the values of λ_t over time, the control planned in the proposal, left the result unchanged
  (adherence 0.813 against 0.795). The scale on the low-evidence tokens is immaterial; the outcome follows the
  scale on the high-evidence tokens.
- **Shrinking with the evidence** leaves the static curve: +7.8 points of adherence over the proposal's rule
  (+7.4 … +8.3), +6.0 over static λ = 2 with the same average scale (+5.6 … +6.4), the melody 100 ms early
  instead of 200 ms, and a FAD lower by 0.25 (0.14 … 0.37). With real-audio melodies the gain over the
  proposal's rule is 15.4 points (14.6 … 16.1).

P1 holds. The reversed rule also shows the limit of acting on whole steps: it loses a part of what guidance is
good for. Its note accuracy (0.725) and text match (0.338) lie between the unguided model (0.665, 0.328) and
static CFG (0.794, 0.380), because lowering the scale of a step removes the suppression along with the
promotion.

### 5.2 Clipped CFG against static CFG at the same scale (P2 – P4)

Paired differences, clipped CFG minus static CFG, both with the zero null and λ = 3:

| | melody adherence (stems) | chroma similarity (full mix) | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|
| POP909, clip 0.25 | +0.050 (+0.046 … +0.054) | +0.006 (−0.003 … +0.016) | 140 instead of 200 ms early | +0.007 (−0.002 … +0.016) | −0.32 (−0.41 … −0.22) | −0.008 (−0.015 … −0.002) |
| POP909, clip 0 | +0.071 (+0.067 … +0.076) | +0.011 (−0.001 … +0.022) | 120 instead of 200 ms early | −0.015 (−0.025 … −0.006) | −0.34 (−0.45 … −0.23) | −0.022 (−0.028 … −0.016) |
| Song Describer, clip 0.25 | +0.092 (+0.085 … +0.098) | +0.024 (+0.016 … +0.032) | 110 instead of 170 ms early | −0.010 (−0.019 … −0.002) | −0.27 (−0.38 … −0.16) | −0.008 (−0.015 … −0.001) |
| Song Describer, clip 0 | +0.136 (+0.128 … +0.144) | +0.039 (+0.030 … +0.049) | 70 instead of 170 ms early | −0.043 (−0.052 … −0.034) | −0.45 (−0.56 … −0.33) | −0.023 (−0.030 … −0.016) |

![timing](figures/pop909_final_timing_fixed.png)

- **P2 holds.** The melody is 60 to 100 ms closer to its target time, the adherence measured on the melody
  stems is 5 to 14 points higher, and the FAD is 0.27 to 0.45 lower. 100 ms before a note change the generated
  melody is already on the new note in 45 % of the cases with `clip = 0`, against 76 % for static CFG.
- **P3 holds.** With `clip = 0.25` the note accuracy stays within one point of static CFG and the text match is
  0.008 lower.
  Against the reversed rule of Section 5.1, at nearly the same adherence (0.881 against 0.886), `clip = 0` has
  +5.4 points of note accuracy (+4.4 … +6.3), +0.020 of text match (+0.013 … +0.026) and +0.11 of production
  quality (+0.07 … +0.15).
- **P4 holds.** On real music the share of first-codebook samples that land on a tail token (below 10⁻⁴ under
  both models) is 1.5 %, 5.3 % and 12.1 % for static λ = 3, 5 and 8, and 0.19 %, 0.22 % and 0.25 % with
  `clip = 0`. From λ = 3 to λ = 6 the FAD of static CFG rises from 2.68 to 2.78 (+0.10, +0.01 … +0.21); with
  `clip = 0` it stays where it is (2.33 and 2.27) while the note accuracy rises from 0.779 to 0.806.
- **The chroma similarity of the full mix does not improve on POP909** (+0.6 and +1.1 points, intervals
  including zero); it improves by 2.4 and 3.9 points with real-audio melodies. Clipping moves the melody to the
  right time without making it more prominent in the mix.

Compared with a constant scale of *equal text match* instead of equal λ, `clip = 0.25` at λ = 3 against static
λ = 2 has +3.2 points of stem adherence (+2.8 … +3.6), the same full-mix similarity (−0.1, −1.0 … +0.9), +1.6
points of note accuracy (+0.7 … +2.5) and a FAD lower by 0.20 (0.10 … 0.29). No constant scale reaches the FAD
of clipped CFG: the lowest static FAD is 2.45, clipped CFG is at 2.27 to 2.36.

### 5.3 Zero null and melody delay (C1, C2)

**C1 — zero null.** At λ = 3 it lowers the FAD from 3.42 to 2.68 (−0.75, −0.88 … −0.60; Song Describer −0.59)
with the stem adherence unchanged, and it removes the bias against the note C (adherence on C frames 0.813
against 0.809 for the other pitch classes). It guides less at the same λ, because its unconditional branch is
closer to the conditional one (mean step evidence 0.025 instead of 0.040 nats), which shows as −2.4 points of
full-mix similarity (−3.0 … −1.8), −2.5 points of note accuracy and −0.04 of production quality.

**C2 — melody delay.** With static λ = 3 it raises the stem adherence from 0.809 to 0.957 (+14.8 points,
+14.4 … +15.2) and the full-mix similarity from 0.771 to 0.909 (+13.9, +13.1 … +14.6), with FAD, note accuracy
and text match unchanged. With real-audio melodies the gains are 25.9 and 14.0 points.

### 5.4 Clipping and delay together

![frontier](figures/pop909_final_frontier_final.png)

All four combinations at λ = 3 with the zero null (test set):

| | melody adherence (stems) | chroma similarity (full mix) | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|
| static CFG | 0.809 | 0.771 | 200 ms early | 0.794 | 2.68 | 0.380 |
| clipped CFG (0.25) | 0.859 | 0.777 | 140 ms early | 0.801 | 2.36 | 0.371 |
| static CFG + delay | 0.957 | 0.909 | 70 ms early | 0.798 | 2.62 | 0.377 |
| clipped CFG (0.25) + delay | 0.951 | 0.858 | 20 ms early | 0.802 | 2.39 | 0.368 |

Once the delay has fixed the timing, clipping changes the trade-off instead of adding adherence. Against
static CFG + delay it has the same stem adherence (−0.6 points, −1.0 … −0.3), a FAD lower by 0.23
(0.14 … 0.33) and a full-mix similarity lower by 5.1 points (4.1 … 6.1): the melody is on time in both, but
less dominant in the mix when its promotion is bounded. Against static CFG + delay at λ = 1.5, the constant
scale with a similar FAD (2.49), clipped CFG + delay has +0.7 points of stem adherence (+0.3 … +1.0), a
full-mix similarity that is not distinguishable (−1.0, −2.0 … +0.2), +4.7 points of note accuracy
(+3.8 … +5.6), +0.011 of text match and a FAD lower by 0.10 (0.01 … 0.19).

Against MusicGen as released:

| | melody adherence (stems) | chroma similarity (full mix) | FAD | note accuracy | text match |
|---|---|---|---|---|---|
| static CFG + zero null + delay | +0.149 (+0.145 … +0.153) | +0.115 (+0.108 … +0.122) | −0.80 (−0.93 … −0.65) | −0.022 | −0.006 |
| clipped CFG + zero null + delay | +0.143 (+0.138 … +0.148) | +0.064 (+0.054 … +0.074) | −1.03 (−1.16 … −0.88) | −0.017 | −0.015 |

### 5.5 Real-audio melodies

Song Describer test set, 656 recordings. The note-accuracy target here is the pitch track of a polyphonic
recording, a noisy reference, hence the lower absolute values.

| | melody adherence (stems) | chroma similarity (full mix) | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|
| no guidance | 0.740 | 0.514 | 30 ms early | 0.368 | 1.84 | 0.362 |
| MusicGen as released, λ = 3 | 0.620 | 0.513 | 170 ms early | 0.526 | 2.62 | 0.414 |
| static CFG, λ = 3 | 0.614 | 0.494 | 170 ms early | 0.506 | 2.02 | 0.413 |
| the proposal's rule | 0.614 | 0.494 | 170 ms early | 0.499 | 2.01 | 0.411 |
| the reversed rule | 0.767 | 0.543 | 50 ms early | 0.427 | 1.79 | 0.367 |
| clipped CFG, clip 0.25 | 0.706 | 0.517 | 110 ms early | 0.496 | 1.75 | 0.405 |
| clipped CFG, clip 0 | 0.750 | 0.533 | 70 ms early | 0.464 | 1.57 | 0.390 |
| static CFG + delay | 0.873 | 0.633 | 40 ms early | 0.503 | 1.96 | 0.413 |
| clipped CFG (0.25) + delay | 0.875 | 0.593 | 20 ms late | 0.492 | 1.64 | 0.405 |

![frontier, real audio](figures/sdd_final_frontier_final.png)

The pattern is the same. Guidance makes the melody early (30 → 170 ms) and costs 12.5 points of stem
adherence; the proposal's rule equals static CFG; the reversed rule and clipped CFG recover the timing; the
delay adds 26 points; and with the delay, clipping trades 4.1 points of full-mix similarity (3.1 … 5.2) for a
FAD lower by 0.32 (0.21 … 0.42). Against MusicGen as released, static CFG + zero null + delay gains 25.3 points
of stem adherence, 12.1 of full-mix similarity and 0.66 FAD; with the clip the gains are 25.5 points, 8.0
points and 0.98 FAD.

### 5.6 The larger model

`facebook/musicgen-melody-large` (3.3 B parameters) on the 50 development melodies of POP909:

| | melody adherence (stems) | chroma similarity (full mix) | melody timing | note accuracy | FAD | text match |
|---|---|---|---|---|---|---|
| no guidance | 0.875 | 0.772 | 80 ms early | 0.664 | 2.61 | 0.355 |
| MusicGen as released, λ = 3 | 0.798 | 0.785 | 200 ms early | 0.810 | 3.79 | 0.376 |
| static CFG, λ = 3 | 0.800 | 0.744 | 190 ms early | 0.803 | 2.81 | 0.384 |
| clipped CFG, clip 0.25 | 0.848 | 0.764 | 130 ms early | 0.796 | 2.71 | 0.362 |
| static CFG + delay | 0.970 | 0.908 | 50 ms early | 0.795 | 2.75 | 0.390 |
| clipped CFG (0.25) + delay | 0.946 | 0.825 | 10 ms early | 0.798 | 2.53 | 0.362 |

The larger model is early by the same amount, and each part acts in the same direction: the zero null lowers
the FAD by 0.98 (0.37 … 1.38), clipping raises the stem adherence by 4.8 points (3.4 … 6.1), the delay by 17.0
points (14.7 … 19.3). Static CFG + zero null + delay gains 17.2 points of stem adherence (15.1 … 19.1), 12.3 of
full-mix similarity (8.6 … 15.5) and 1.04 FAD (0.48 … 1.48) over the model as released. With the delay, clipping
costs 2.3 points of stem adherence (0.8 … 4.1), 8.2 of full-mix similarity (3.5 … 13.1) and 0.028 of text
match; its FAD is lower by 0.22, which fifty melodies do not resolve (−0.51 … +0.16).

## 6. Conclusion

**The proposal's question.** A scale that adapts to the evidence changes the outcome when it holds guidance
back where the evidence is high, and not when it adds guidance there. In its token-level form, clipped CFG,
it improves on a constant scale in two respects: the melody is closer to its target time (5 to 14 points of
adherence on the melody stems at the same λ) and the audio is closer to real music (FAD lower by 0.27 to
0.45). It does not make the melody more prominent in the mix: the chroma similarity of the full mix is
unchanged on POP909 and 2 to 4 points higher with real-audio melodies.

**What improves melody adherence most** is a static fix that the timing analysis led to, the melody delay
(+14.8 points on the stems, +13.9 on the full mix), together with the zero null (FAD −0.75). These two need no
adaptive scale.

**Which setting to use.**

| goal | setting | stems | full mix | FAD |
|---|---|---|---|---|
| highest melody adherence | static CFG, λ = 3, zero null, delay 0.128 s (`static+zn+delay`) | 0.957 | 0.909 | 2.62 |
| lowest FAD at the same adherence on the stems | clipped CFG, λ = 3, clip 0.25, zero null, delay 0.128 s (`clipped+zn+delay`) | 0.951 | 0.858 | 2.39 |
| no delay possible | clipped CFG, λ = 3, clip 0, zero null (`clipped+zn`) | 0.881 | 0.781 | 2.33 |
| for reference: MusicGen as released | static CFG, λ = 3 | 0.808 | 0.795 | 3.42 |

**What the settings cost.** Against MusicGen as released, both delayed settings are lower in note accuracy
(by 1.7 to 2.2 points) and in production quality (by 0.05 to 0.06), which comes with the zero null; the clipped
one is also 0.015 lower in text match.

**Scope.** The results are for MusicGen-melody (1.5 B; the 3.3 B model on 50 melodies), 10-second clips, the
default sampling settings and one seed, with symbolic melodies (POP909) and real-audio melodies (Song
Describer). The clip and the delay were chosen on 50 development melodies and are in physical units (nats,
seconds), so they carry over between the two benchmarks unchanged.

## Appendix: where things are

| | |
|---|---|
| `src/infer_base.py` | vanilla MusicGen inference in one file; `guide()` is Eq. (1) |
| `src/infer_static_cfg.py` | static CFG, the baseline of every comparison |
| `src/infer_adaptive_cfg.py` | the proposal's rule |
| `src/infer_capped_cfg.py` | the reversed rule |
| `src/infer_clipped_cfg.py` | clipped CFG |
| `src/infer_zero_null_cfg.py`, `src/infer_melody_delay.py` | zero null, melody delay |
| `src/generate.py` | generate one clip with any method |
| `src/scripts/run_final.sh`, `src/scripts/run_large_model.sh` | the test-set runs and the larger-model runs |
| `src/scripts/make_figures.sh` | the figures of this document and `outputs/metrics/*_report.md`, which hold every row and every paired comparison |
| `docs/exploration/` | the log of the development phase, one page per tested variant (not needed to follow this document) |
