# A local guidance scale for melody-conditioned MusicGen

This document is self-contained: why the study was done, what was asked, what was built, what the experiments
show and what follows. How to rerun everything is in the [README](../README.md).

## Summary

**Motivation and question.** Classifier-free guidance (CFG) multiplies the evidence that the condition gives
about the next token by one constant scale λ, the same for every token, although what the condition has to say
differs from token to token. The project proposal suggests a scale that adapts to each step. This study asks,
for MusicGen-melody exactly as released and without any training: what does one constant scale trade, and what
can a scale that differs from token position to token position add?

**Hypothesis.** The proposal's: the scale should be larger where the condition carries more evidence. The one
this study arrives at and confirms: a constant scale is already saturated where the evidence is large, and it
overshoots at one kind of position, just before the conditioning melody changes, where it promotes the next
note too early; a local scale should therefore hold the promotion back there and leave everything else alone.

**What was found.**

1. *Measuring first.* Under guidance MusicGen reproduces the conditioning melody almost perfectly, but about
   one conditioning frame (130 – 200 ms) early. The usual frame-by-frame adherence counts this as error, and
   under it guidance *lowers* adherence; with the constant offset removed guidance raises it from 0.91 to
   0.96. Both readings are reported throughout.
2. *A constant scale.* Control and per-clip quality saturate between λ = 1.5 and 2 while the distance to real
   music (FAD) keeps rising.
3. *A local scale: direction.* Raising the scale where the evidence is high, as proposed, is the same as a
   constant scale. Lowering it changes the result, and only through where it is lowered.
4. *A local scale: criterion and object.* The positions that matter are those just before the conditioning
   melody changes, where guidance promotes the next note before it is due. Guidance does two things, promoting
   favoured candidates and suppressing disfavoured ones; only the promotion needs to be local.

**The rule: promotion hold** ([`src/infer_hold_cfg.py`](../src/infer_hold_cfg.py)). With `d_t(a) = log p_c(a) −
log p_u(a)` the evidence of candidate `a`:

```
log p~(a) = log p_c(a) + (λ_t − 1) · max(d_t(a), 0) + (λ − 1) · min(d_t(a), 0)
λ_t = 0 while the conditioning melody changes within the next 0.2 s (at most half of the ending note), else λ
```

**Result on the held-out sets** (859 POP909 melodies and 656 real-audio melodies; differences to MusicGen's
default, static λ = 3, with 95 % intervals):

| | POP909 | real-audio melodies |
|---|---|---|
| melody adherence, frame-exact | 0.808 → 0.912, **+0.104** (0.099 … 0.109) | 0.620 → 0.758, **+0.138** (0.131 … 0.146) |
| melody adherence, offset removed | 0.961 → 0.948, −0.013 (−0.015 … −0.010) | 0.889 → 0.889, −0.000 (−0.005 … +0.005) |
| melody timing | 200 ms early → 100 ms early | 170 ms early → 90 ms early |
| note accuracy | +0.005 (−0.001 … +0.010) | −0.004 (−0.010 … +0.002) |
| text match | −0.003 (−0.008 … +0.001) | −0.000 (−0.005 … +0.005) |
| production quality | +0.02 (−0.00 … +0.05) | −0.02 (−0.06 … +0.00) |
| FAD (lower is better) | −0.13 (−0.23 … −0.03) | −0.22 (−0.32 … −0.11) |

No constant scale reaches this frame-exact adherence: the best one is no guidance at all, which the rule
beats on both readings and on every control and per-clip measure (not on the FAD: 3.29 against 2.45 and 2.39
against 1.84). A second seed on both sets reproduces the table (two seeds pooled: +0.104 and +0.140
frame-exact, −0.013 and −0.001 offset removed); with twice the clips the other differences that can be
resolved are all below one point. On the larger model (3.3 B parameters) the same settings give +0.085 and
+0.114 frame-exact and −0.016 and −0.024 offset removed on the same held-out sets. The proposal's own rule
differs from static λ = 3 by less than 0.01 on every adherence measure.

**Conclusion.** A locally adaptive scale helps, in one specific way: it should go *down*, on the *promotion*
only, just *before the melody changes*. That takes back most of the early start that guidance introduces
(100 of 120 ms on POP909, 80 of 140 ms on the real-audio melodies) at a cost of less than one point in note
accuracy, text match and per-clip quality. For the melody up to a constant shift it is level with the default
on the real-audio melodies and 1.3 points below it on POP909: there a constant scale is already saturated.
Rules that limit the promotion per candidate or by the step evidence have a second use, a lower FAD at the
same adherence (Section 5.7).

**On separate scales for text and melody** (Section 6). With a third forward pass, text and melody can be
guided with separate scales; text 3 and melody 2 keep the melody adherence of joint λ = 2 with a better text
match and a lower FAD. The hold, applied unchanged to the melody term, works there as on the joint scale
(+0.102 and +0.174 frame-exact against the same scales without it), and the two gains add up: a FAD at or near
that of no guidance (2.51 against 2.39 on POP909, 1.73 against 1.82 on real audio, two seeds), better than no
guidance on every other measure, with a frame-exact adherence of 0.938 and 0.839, at about 3 points of note
accuracy against the joint hold.

## 1. Background and question

### 1.1 MusicGen-melody and classifier-free guidance

MusicGen represents audio as discrete tokens: four parallel streams (codebooks) at 50 frames per second, each
token one of 2048 candidates. A transformer predicts the next token of every stream from the tokens so far and
from a condition `c`: a text and a melody. The melody is a *chromagram*, one of twelve pitch classes every
128 ms; it is time-aligned, frame *f* says which note sounds at *f* × 128 ms.

At every step the model computes two distributions over the candidates, `p_c` with the condition and `p_u`
without it, and samples from their extrapolation (classifier-free guidance, CFG; Eq. 1 of the proposal):

```
log p~(a) = log p_u(a) + λ · d_t(a),        d_t(a) = log p_c(a) − log p_u(a)                    (Eq. 1)
```

- `λ` is the **guidance scale**: one constant for every token. λ = 1 samples from `p_c` (no guidance); the
  default of MusicGen is λ = 3.
- `d_t(a)` is the **evidence** of candidate `a` in nats: how much more likely the condition makes it.
- `s_t = Σ_a p_c(a)·d_t(a) = KL(p_c ‖ p_u)` is the **evidence of the step**.

Written as `log p~(a) = log p_c(a) + (λ − 1)·d_t(a)`, Eq. (1) shows the two things guidance does at a step: it
**promotes** the candidates the condition favours (`d_t > 0`) and **suppresses** those it disfavours
(`d_t < 0`).

### 1.2 The proposal

The project proposal ([`Project_Proposal.pdf`](Project_Proposal.pdf)) observes that one constant λ scales all
evidence alike, although the evidence differs from step to step: large where the melody specifies a new note,
small during a held note. It proposes a scale per step that grows with the evidence,

```
λ_t = 1 + (λ_max − 1) · min(1, s_t / τ)
```

and asks whether such a scale beats the best constant one.

### 1.3 The questions of this study

A scale that may differ from position to position contains the constant scale as a special case, so the
question is not whether it *can* be as good, but what to do with the freedom:

1. **Constant scale.** With MusicGen as released, is there a trade-off between music quality and
   controllability?
2. **Local scale.** Where should the scale go up and where down? Decided by which criterion? With what result?
3. What is the simplest rule that keeps what is gained?
4. **Separate scales.** Does the rule still work when text and melody are guided with separate scales and it
   acts on the melody term only?

**Hypotheses.** The proposal's hypothesis (H-up): steps with much evidence deserve a larger scale and steps
with little evidence a smaller one, so a scale that grows with the evidence beats any constant scale. The
experiments of Sections 5.2 – 5.4 lead to a second one (H-hold): a constant scale is already past saturation
where the evidence is large; what it gets wrong is the timing, because it promotes the next note of the melody
before it is due; so the scale should go down, on the promotion only, at the positions just before the
conditioning melody changes. Sections 5.5 – 5.8 test H-hold on development data, held-out data and a larger
model; Section 6 applies it to separate scales for text and melody.

Nothing is trained and the model is not changed: every experiment changes only how the two (in Section 6, three) forward
passes of a sampling step are combined.

## 2. Setup

**Model.** `facebook/musicgen-melody` (1.5 B parameters) exactly as released, default sampling (temperature 1,
top-250), 10 s per clip. The inference loop is re-implemented in one file, [`src/infer_base.py`](../src/infer_base.py),
and produces the same tokens as Meta's code for the same seed; every rule overrides one function of it,
`guide()`, which is Eq. (1).

**Data.**

| benchmark | melody | text | clips |
|---|---|---|---|
| POP909 | melody track of a pop song (MIDI), a 10 s excerpt rendered and converted to a chromagram | a caption from the Song Describer dataset | 50 development + 859 held out |
| Song Describer | the chromagram MusicGen extracts from 10 s of a real recording | the caption of that recording | 50 development + 656 held out |

**Protocol.** Every design decision was made on the development clips with one seed: about 360 settings of 50
clips on POP909 and 90 on the real-audio melodies. The rules the development phase converged on were then
generated once on the held-out sets. All methods generate the same clips with the same random numbers.

**Measures.**

| measure | meaning |
|---|---|
| melody adherence, **frame-exact** | The melody is extracted from the generated audio the way MusicGen extracts a melody condition (source separation, then a chromagram). Share of melody frames (128 ms) whose pitch class equals the conditioning melody, frame by frame. Time alignment counts. |
| melody adherence, **offset removed** | The same, with each clip read at its best constant offset of −2 … +1 frames: the melody up to a constant shift. Section 3 explains why both readings are needed. |
| full-mix similarity | The adherence computed on the whole mix instead of the separated melody (the metric of the MusicGen paper); it also needs the melody to dominate the accompaniment. Given with the offset removed. |
| note accuracy | Pitch-class accuracy of the predominant-f0 track (10 ms resolution) after removing its time shift. |
| timing | That time shift; negative = the generated melody is early. |
| text match | CLAP similarity between prompt and audio. |
| production quality, SongEval | Per-clip quality predictors: AudioBox-Aesthetics production quality; SongEval, mean of five aesthetic scores (trained on full songs, so only differences are used). |
| FAD | Fréchet audio distance of the set of clips to 7 661 real-music segments (VGGish). A property of the set: on 50 clips it only ranks large differences, so it carries weight only on the held-out sets. |

Differences between two runs are paired over the clips, with 95 % bootstrap intervals in parentheses. The metric
code is checked against known answers ([`src/tests/test_metrics.py`](../src/tests/test_metrics.py)).

## 3. Two readings of melody adherence

Checking the metrics before using them showed that the frame-exact adherence, the metric of the proposal and
of the MusicGen paper, contains a constant time offset (859 held-out POP909 melodies, constant scale):

| λ | frame-exact | offset removed | clips whose melody is one frame early | pitch only (frames away from note changes) | timing |
|---|---|---|---|---|---|
| 1 | 0.888 | 0.905 | 25 % | 0.963 | −80 ms |
| 1.5 | 0.857 | 0.956 | 87 % | 0.995 | −150 ms |
| 2 | 0.831 | 0.964 | 97 % | 0.997 | −170 ms |
| 3 | 0.808 | 0.961 | 99 % | 0.998 | −200 ms |
| 6 | 0.789 | 0.952 | 100 % | 0.998 | −220 ms |

Under guidance the melody is reproduced almost perfectly, **one conditioning frame early**. The frame-exact
number counts that as an error in every frame next to a note change.

![alignment](figures/alignment.png)

The offset has a cause in the model. The released checkpoint was trained with a chroma cache that cuts the
melody of a training segment at a whole frame (`int(frame_rate · seek_time)`), so the melody it saw was up to
one frame behind the audio. The likelihood of real music under the conditional model is indeed highest when
the audio runs 0 – 128 ms ahead of its melody (left panel; 138 real excerpts). The guided distribution
prefers audio that is 130 – 190 ms ahead (right panel): guidance pushes the melody to the early edge of what
the model was trained with, and beyond.

Whether "the melody arrives 130 ms early" is an error depends on the use: it is inaudible in a clip heard on
its own, and it matters when the output must stay aligned with the input. **Both readings are therefore
reported side by side, and a conclusion is only called general if it holds under both.** A constant delay of
the melody input would remove the offset by construction; that is a re-alignment of the input, not a guidance
method, and is not used.

## 4. A constant scale: the trade-off

![static trade-off](figures/static_tradeoff.png)

859 held-out POP909 melodies, MusicGen as released:

| λ | adherence, frame-exact | adherence, offset removed | full mix | note accuracy | text match | production quality | SongEval | FAD ↓ |
|---|---|---|---|---|---|---|---|---|
| 1 (no guidance) | **0.888** | 0.905 | 0.786 | 0.665 | 0.328 | 7.40 | 2.47 | **2.45** |
| 1.5 | 0.857 | 0.956 | 0.915 | 0.781 | 0.369 | 7.64 | 2.59 | 2.74 |
| 2 | 0.831 | **0.964** | 0.941 | 0.805 | 0.370 | **7.69** | 2.64 | 3.08 |
| 3 (default) | 0.808 | 0.961 | **0.946** | 0.819 | 0.383 | 7.68 | 2.67 | 3.42 |
| 6 | 0.789 | 0.952 | 0.939 | **0.822** | **0.392** | 7.68 | **2.68** | 3.61 |

- **There is a trade-off, and it is lopsided.** Guidance buys control over melody and text and per-clip
  quality, and pays in distance to real music. Nearly all of the gain arrives between λ = 1 and 1.5 (offset
  removed adherence +0.051, note accuracy +0.116, text match +0.041, production quality +0.25, each with an
  interval far from zero). From 1.5 to 3 the adherence moves by +0.005 (0.003 … 0.008) and the text match by
  +0.014 (0.009 … 0.019), while the FAD rises by 0.68 (0.55 … 0.81). Past λ = 2 the adherence falls again.
- **Two notions of quality disagree.** Per-clip scores rise with guidance and saturate; the FAD worsens
  monotonically.
- **Read frame-exact, guidance lowers adherence** (−0.080 from λ = 1 to 3): the offset of Section 3.

**Answer to question 1.** Yes, there is a trade-off, but control and per-clip quality saturate by λ ≈ 1.5 – 2
and the default λ = 3 pays FAD for almost nothing. The local scale is studied on this joint scale, which is the
proposal's setting and MusicGen's default.

## 5. A local scale

### 5.1 The space of rules

Every rule below is Eq. (1) with a weight on the guidance term that is no longer constant,

```
log p~(a) = log p_c(a) + (λ − 1) · w · d_t(a)
```

and differs in three choices: what the weight depends on (**criterion**), whether it rises or falls with it
(**direction**), and what it applies to (**object**: the whole term at a position, only the promoted
candidates, or each candidate separately). Criteria computed inside the sampling step: the step evidence
`s_t` (the proposal's), the uncertainty of the conditional model `H(p_c)`, the codebook. Criterion read from
the condition: whether the conditioning melody changes within the next fraction of a second. Each rule is a
few lines in `src/exploration/`; a rule with a threshold uses per-codebook quantiles of its signal under
static λ = 3. All of it on 50 development melodies; details and every number in
[`exploration/09_local_scale.md`](exploration/09_local_scale.md).

### 5.2 Where guidance acts

Scale 3 on one group of positions, scale 1 on all others:

| guided positions | mean scale | frame-exact | offset removed | timing | note accuracy | text match |
|---|---|---|---|---|---|---|
| none (λ = 1) | 1.00 | 0.877 | 0.899 | −80 ms | 0.665 | 0.359 |
| all (λ = 3) | 3.00 | 0.797 | 0.963 | −190 ms | 0.810 | 0.384 |
| the 10 % with the highest step evidence | 1.27 | 0.819 | 0.963 | −170 ms | 0.783 | 0.383 |
| the 0.3 s before each change of the melody | 1.78 | 0.787 | 0.956 | −190 ms | 0.759 | 0.377 |
| all but the 0.3 s before a change | 2.22 | 0.898 | 0.940 | −100 ms | 0.804 | 0.387 |
| all but random windows of 0.3 s (control) | 2.32 | 0.831 | 0.957 | −160 ms | 0.789 | 0.390 |

A tenth of the positions produces everything static CFG does to the melody, the early start included. In time
these are the moments before the conditioning melody changes: guiding only there gives the full offset;
guiding everywhere but there keeps the melody on time and keeps the note accuracy and the text match. Random
windows of the same length do nothing of the kind.

### 5.3 Up or down, and by which criterion

![local scale map](figures/local_scale_map.png)

Each mark is one rule on the 50 development melodies. The grey curve is the constant scale.

**Scaling up coincides with a constant scale.** The proposal's rule (1 → 3 with the step evidence, mean scale
2.1) differs from static λ = 3 by +0.005 (−0.004 … +0.014) frame-exact and −0.001 (−0.008 … +0.006) offset
removed, with the same timing, note accuracy and text match. The same holds with the uncertainty as signal,
with a later ramp, and for 1 → 6, which is static λ = 6. Where it matters the default scale is already past
saturation, and elsewhere the scale is immaterial.

**Scaling down changes the outcome, and the placement is what does it** (scale 3 → 1 where the signal is high):

| criterion | mean scale | frame-exact | offset removed | timing | note accuracy | text match | production quality |
|---|---|---|---|---|---|---|---|
| step evidence — the proposal reversed | 2.08 | 0.866 | 0.939 | −120 ms | 0.752 | 0.355 | 7.57 |
| … the same scales shuffled over time (control) | 2.08 | 0.808 | 0.963 | −180 ms | 0.773 | 0.388 | 7.68 |
| uncertainty of the conditional model | 1.77 | 0.873 | 0.935 | −110 ms | 0.757 | 0.367 | 7.64 |
| codebook (1 / 1.5 / 2 / 3 from coarse to fine) | 1.88 | 0.876 | 0.943 | −110 ms | 0.751 | 0.390 | 7.74 |
| **a melody change within the next 0.3 s** | 2.22 | **0.898** | 0.940 | −100 ms | **0.804** | 0.387 | 7.69 |

The best criterion is the melody itself, which is an input and known in advance. Lowering the scale where it is
about to change keeps the note accuracy, text match and production quality of λ = 3 (differences −0.007,
+0.003, −0.01, none significant) and moves the frame-exact adherence from 0.797 to 0.898 (+0.101,
0.081 … 0.119). The step evidence finds the same moments less precisely and gives up more (note accuracy
−0.058, text match −0.029, both significant).

**With the offset removed nothing is gained by any per-position scale:** every row is 2 – 3 points below static
λ = 3. The early start and the offset-removed gain of guidance are made at the same positions.

### 5.4 What to lower: the promotion

The two things guidance does at a step can be scaled apart:

```
log p~(a) = log p_c(a) + (λ↑ − 1) · max(d_t(a), 0) + (λ↓ − 1) · min(d_t(a), 0)
```

With constant scales, promotion alone (λ↑ = 3, λ↓ = 1) is static CFG as far as the melody goes — adherence
0.793 frame-exact, 0.957 offset removed, 200 ms early, FAD 3.62. Suppression alone (λ↑ = 1, λ↓ = 3) keeps
the note accuracy (0.794), text match (0.383) and production quality (7.69) of λ = 3 with the melody near its
unguided timing (0.887 / 0.944, 110 ms early) and a FAD of 2.72. **The early start is made by promotion; most
of the rest of what guidance gives is made by suppression.**

So only the promotion scale is made local, and the rules of Section 5.3 improve:

| promotion scale λ↑_t (λ↓ = 3) | frame-exact | offset removed | timing | note accuracy | text match | production quality | FAD (50 clips) |
|---|---|---|---|---|---|---|---|
| 3 → 1 with the step evidence | 0.885 | 0.951 | −120 ms | 0.798 | 0.382 | 7.71 | 2.80 |
| 1 → 3 with the step evidence (other direction) | 0.789 | 0.962 | −200 ms | 0.819 | 0.383 | 7.64 | 3.70 |
| 1 while a melody change is 0.3 s ahead | 0.873 | 0.947 | −120 ms | 0.810 | 0.382 | 7.75 | 3.27 |
| 0 while a melody change is 0.3 s ahead | 0.919 | 0.929 | −40 ms | 0.777 | 0.378 | 7.68 | 2.91 |
| **0 while a melody change is 0.25 s ahead** | **0.932** | 0.938 | −50 ms | 0.788 | 0.383 | 7.69 | 3.14 |
| … at random times instead (control) | 0.846 | 0.944 | −150 ms | 0.781 | 0.388 | 7.68 | 3.49 |

- With the step evidence as criterion, lowering only the promotion beats lowering the whole scale at the same
  threshold: +0.037 offset-removed adherence (0.024 … 0.052), +0.068 note accuracy (0.034 … 0.105), +0.028
  text match (0.006 … 0.050), +0.17 production quality (0.05 … 0.30).
- With the melody as criterion, the promotion can be switched off altogether without the loss of quality that
  switching off the whole scale brings (a whole scale of 0 before changes: adherence 0.807, text match 0.341).

### 5.5 The rule: promotion hold

```
log p~(a) = log p_c(a) + (λ_t − 1) · max(d_t(a), 0) + (λ − 1) · min(d_t(a), 0)

λ_t = λ_hold    if the conditioning melody changes pitch class within the next `hold` seconds
λ_t = λ         everywhere else
```

The promotion of favoured candidates is held back while a change of the melody is ahead; the suppression of
disfavoured candidates stays at λ everywhere. The hold covers at most a `share` of the note that ends at the
change, so that short notes keep some promotion (Section 5.6). The changes are read from the
melody condition the model is given, so the rule needs nothing beyond the inputs of MusicGen, no threshold
fitted to the model, and the two forward passes of ordinary CFG. The implementation, [`src/infer_hold_cfg.py`](../src/infer_hold_cfg.py):

```python
class HoldCFG(MusicGenInference):
    hold = 0.2  # seconds before a change of the melody during which the promotion is held back
    share = 0.5  # the hold covers at most this share of the note that ends at the change (0: no limit)
    lam_hold = 0.0  # promotion scale during the hold (1: no promotion beyond p_c; 0: favoured candidates fall back to p_u)

    def generate_tokens(self, cond, n_frames):
        melody = cond["self_wav"][0]  # [rows, T_c, dim]: one embedding per frame of the melody, conditional rows first
        melody = melody[:melody.shape[0] // self.n_branches].float()
        extractor = self.lm.condition_provider.conditioners["self_wav"].chroma
        changed = (melody[:, 1:] != melody[:, :-1]).any(dim=-1)  # [B, T_c - 1]: the melody changes between two frames
        # Integer time in units of 1 / (2 * sample_rate * frame_rate) s. The change between melody frames f and f + 1
        # lies at (f + 0.5) * winhop / sample_rate; audio frame k starts at k / frame_rate.
        rate, unit = int(self.frame_rate), 2 * extractor.sample_rate
        change = (2 * torch.arange(changed.shape[1], device=self.device) + 1) * extractor.winhop * rate  # [T_c - 1]
        frame = (torch.arange(n_frames, device=self.device) * unit)[:, None]  # [T, 1]
        changed = changed & (change < n_frames * unit)  # changes after the end of the clip do not count
        reach = torch.full_like(changed, round(self.hold * unit * rate), dtype=torch.long)  # length of the hold [B, T_c - 1]
        if self.share > 0:  # ... limited to a share of the note between the previous change and this one
            previous = torch.cummax(torch.where(changed, change, 0), dim=1).values
            previous = torch.cat([torch.zeros_like(previous[:, :1]), previous[:, :-1]], dim=1)
            reach = torch.minimum(reach, ((change - previous).double() * self.share).long())
        ahead = (frame >= (change - reach)[:, None, :]) & (frame < change)  # [B, T, T_c - 1]: the change is ahead
        held = (changed[:, None, :] & ahead).any(dim=-1)  # [B, T]: the promotion is held at this frame
        held = held[:, None, :].repeat(1, self.lm.num_codebooks, 1).float()
        pattern = self.lm.pattern_provider.get_pattern(n_frames)  # frames -> sequence steps (delay pattern)
        self._held = pattern.build_pattern_sequence(held, 0.0)[0] > 0.5  # [B, K, S]
        self._step = 0
        return super().generate_tokens(cond, n_frames)

    def guide(self, cond_logits, uncond_logits):  # both [B, K, card]
        self._step += 1  # the sequence step being sampled
        logp_c = torch.log_softmax(cond_logits.float(), dim=-1)  # log p(a_t | a_<t, c)
        logp_u = torch.log_softmax(uncond_logits.float(), dim=-1)  # log p(a_t | a_<t)
        d = logp_c - logp_u  # d_t, the evidence
        lam_up = torch.where(self._held[..., self._step, None], self.lam_hold, self.cfg_coef)  # lambda_t
        return logp_c + (lam_up - 1) * d.clamp(min=0) + (self.cfg_coef - 1) * d.clamp(max=0)
```

Defaults: λ = 3 (MusicGen's), hold = 0.2 s, share = 0.5, λ_hold = 0. With them, on the 50 development
melodies and against static λ = 3: frame-exact adherence **+0.121** (0.101 … 0.137), offset-removed adherence
−0.015 (−0.024 … −0.006); full-mix similarity −0.010, note accuracy +0.004, text match −0.003, production
quality −0.09, SongEval −0.03, FAD −0.55 (none of the six significant). Against no guidance: +0.040
frame-exact, +0.050 offset removed, +0.149 full mix, +0.150 note accuracy, +0.16 SongEval (all significant).
Against static λ = 1.5: +0.065 frame-exact (0.048 … 0.083), +0.042 full mix and +0.047 note accuracy (both
significant), ±0.000 offset removed.

### 5.6 Ablations

All on the 50 development melodies unless stated; the rule is run from its own file.

**Length of the hold, scale during the hold, base scale** (λ = 3, λ_hold = 0, no limit on the share, unless
stated).

| | frame-exact | offset removed | timing | note accuracy | text match | production quality | SongEval |
|---|---|---|---|---|---|---|---|
| hold 0.1 s | 0.822 | 0.959 | −170 ms | 0.794 | 0.385 | 7.66 | 2.73 |
| hold 0.15 s | 0.882 | 0.943 | −110 ms | 0.797 | 0.382 | 7.65 | 2.68 |
| **hold 0.2 s** | 0.912 | 0.948 | −90 ms | 0.817 | 0.385 | 7.61 | 2.72 |
| hold 0.3 s | 0.909 | 0.930 | −80 ms | 0.788 | 0.394 | 7.60 | 2.65 |
| λ_hold = 1 (promotion only switched off) | 0.844 | 0.957 | −140 ms | 0.804 | 0.393 | 7.69 | 2.73 |
| λ_hold = 0.5 | 0.880 | 0.944 | −120 ms | 0.813 | 0.376 | 7.58 | 2.69 |
| λ_hold = −1 (favoured candidates pushed down) | 0.937 | 0.953 | −70 ms | 0.822 | 0.380 | 7.54 | 2.67 |
| λ_hold = −3 | 0.945 | 0.956 | −60 ms | 0.806 | 0.376 | 7.55 | 2.61 |
| base scale λ = 2 | 0.934 | 0.941 | −70 ms | 0.808 | 0.359 | 7.49 | 2.57 |
| base scale λ = 6 | 0.861 | 0.955 | −130 ms | 0.819 | 0.398 | 7.74 | 2.69 |

The hold has to cover the stretch in which the next note is already likely; a tenth of a second is too short.
The lower the promotion scale during the hold, the more the melody is on time; a negative scale pushes the
favoured candidates below their unconditional probability and brings the two readings together on these
melodies (0.937 / 0.953) at a small cost in production quality. A larger base scale trades time alignment for
text match and production quality, as it does without the hold.

**Which part of the hold matters.** The promotion switched off in only a part of the 0.2 s before a change
(λ = 3, no limit on the share; frame-exact / offset removed / timing):

| promotion off … before the change | POP909 | real audio |
|---|---|---|
| never (static λ = 3) | 0.797 / 0.963 / −190 ms | 0.627 / 0.883 / −150 ms |
| from 0.1 s to the change | 0.822 / 0.959 / −170 ms | 0.686 / 0.908 / −130 ms |
| from 0.2 s to 0.1 s | 0.813 / 0.972 / −160 ms | 0.668 / 0.913 / −120 ms |
| from 0.2 s to 0.05 s | 0.857 / 0.954 / −120 ms | 0.747 / 0.877 / −70 ms |
| **from 0.2 s to the change** | 0.912 / 0.948 / −90 ms | 0.803 / 0.844 / −50 ms |

The two halves of the window do not add up: each alone moves the frame-exact adherence by 2 – 6 points, both
together by 12 and 18. Giving the promotion back for the last 50 ms costs 5.6 (4.3 … 6.8) and 5.5
(3.4 … 7.7) points. The hold has to reach the change without a gap: wherever the promotion returns before
the change, the next note starts there.

**The share of the note.** A hold of fixed length must not eat the note. The real-audio melodies change every
0.38 s on average, and 0.2 s before every change is 45 % of such a melody. With the hold limited to a share of
the note that ends at the change (50 development clips of each benchmark):

| | POP909: frame-exact | offset removed | full mix | real audio: frame-exact | offset removed | full mix |
|---|---|---|---|---|---|---|
| static λ = 1.5 | 0.852 | 0.948 | 0.903 | 0.712 | 0.895 | 0.653 |
| static λ = 3 | 0.797 | 0.963 | 0.955 | 0.627 | 0.883 | 0.671 |
| hold 0.2 s, no limit | 0.912 | 0.948 | 0.927 | 0.803 | 0.844 | 0.627 |
| hold 0.2 s, at most a third of the note | 0.866 | 0.949 | 0.945 | 0.691 | 0.909 | 0.677 |
| **hold 0.2 s, at most half (the default)** | 0.917 | 0.948 | 0.945 | 0.782 | 0.899 | 0.665 |
| hold 0.2 s, at most two thirds | 0.915 | 0.949 | 0.941 | 0.802 | 0.873 | 0.647 |
| the second half of every note (no length) | 0.929 | 0.948 | 0.937 | 0.774 | 0.890 | 0.664 |
| the default with λ_hold = −1 | 0.937 | 0.950 | 0.944 | 0.796 | 0.877 | 0.661 |

Without the limit the hold costs 4 points of offset-removed adherence on the real-audio melodies; limited to
half the note it costs none there (0.899 against 0.883 for static λ = 3 and 0.895 for λ = 1.5) and the POP909
numbers, whose notes are longer, do not move. A third of the note is too little: the shortest notes last
256 ms, and a hold below about 0.13 s does nothing. Two thirds moves two points from one reading to the other.
With the share at one half the length matters little, and the rule can be stated without it ("no promotion in
the second half of a note"). λ_hold = −1 adds 2 and 1.4 points frame-exact and costs 2 points with the offset
removed on the real-audio melodies, so the default is 0.

**Four seeds** (200 clips per setting, paired over melodies):

| | frame-exact | offset removed | full mix | text match | production quality | SongEval |
|---|---|---|---|---|---|---|
| static λ = 1 | 0.880 | 0.896 | 0.802 | 0.356 | 7.40 | 2.51 |
| static λ = 1.5 | 0.847 | 0.954 | 0.925 | 0.378 | 7.63 | 2.66 |
| static λ = 3 | 0.792 | 0.958 | 0.950 | 0.388 | 7.68 | 2.68 |
| **promotion hold (defaults)** | 0.914 | 0.949 | 0.943 | 0.384 | 7.68 | 2.68 |
| … with λ_hold = −1 | 0.940 | 0.951 | 0.944 | 0.378 | 7.60 | 2.67 |
| … without the limit on the share | 0.914 | 0.945 | 0.929 | 0.385 | 7.65 | 2.69 |

Promotion hold against static λ = 3: +0.122 frame-exact (0.109 … 0.137), −0.009 offset removed
(−0.014 … −0.004), −0.007 full mix; note accuracy −0.003, text match −0.004, production quality +0.01,
SongEval +0.00 (none of the four significant). Against static λ = 1.5: +0.067 frame-exact (0.055 … 0.080),
+0.017 full mix and +0.036 note accuracy (both significant), and an offset-removed adherence that is not
distinguishable (−0.004, −0.012 … +0.003). With λ_hold = −1: +0.149 frame-exact (0.130 … 0.165) and −0.007
offset removed (−0.013 … −0.001) against static λ = 3, at −0.08 production quality (−0.13 … −0.02). Over the
four seeds the standard deviation of each adherence number is below 0.01.

**Without knowing the melody.** The proposal's statistic can stand in for the melody: a promotion scale that
falls from 3 to 1 as the step evidence rises reaches 0.885 frame-exact and 0.951 offset removed (Section 5.4);
one threshold shared by all codebooks does as well (τ = 0.03 nats: 0.885 / 0.943). It is the proposal's rule
with two changes: the direction, and the object. It stays 3 – 5 points of frame-exact adherence behind the
hold, because the evidence marks the moments before a change less sharply than the melody does.

**One scale per candidate token.** Bounding the promotion of each candidate (`log p~ = log p_c +
(λ − 1)·min(d_t, clip)`, [`exploration/infer_clipped_cfg.py`](../src/exploration/infer_clipped_cfg.py)) needs
neither the melody nor a threshold per codebook. With λ = 6 and clip = 0.1 it has 0.854 frame-exact and 0.965
offset removed: against static λ = 2, the constant scale with the same offset-removed adherence, +0.042
frame-exact (0.026 … 0.057) and +0.040 note accuracy (0.010 … 0.072). It gives nothing up with the offset
removed, and gains a third of what the hold gains frame-exact. Used together with the hold
([`exploration/infer_hold_clipped_cfg.py`](../src/exploration/infer_hold_clipped_cfg.py)) the two limits act on
the same quantity and do not add up: the clip lowers the FAD of the hold to that of λ = 1.5 and takes back
3 – 5 points of full-mix similarity, and no combination is better than the hold alone under both readings.
Leaving the evidence of implausible candidates unscaled — the proposal's "tail noise", taken per candidate —
changes nothing: sampled tail tokens are 0.3 % of all tokens at λ = 3 and are not what guidance costs.

**Other criteria for the position.** The uncertainty of the conditional model behaves like the step evidence in
both directions. A scale by codebook (1 / 1.5 / 2 / 3 from coarse to fine) keeps the unguided timing with the
text match of λ = 3 but less melody (0.876 / 0.943); a hold on the first codebook alone does nothing. A scale
by position in the clip does not touch the timing: without guidance in the first second, or in the second
half, the melody is as early as with it.

**Controls.** The scales of the reversed rule shuffled over time, or averaged per codebook, are static CFG
again; windows at random times give 0.846 frame-exact where the placed ones give 0.919. A lower sampling
temperature does not reproduce the effect: it sharpens far more (sampling entropy 1.73 nats at temperature 0.8,
against 3.55 with the hold and 3.37 at static λ = 3), leaves the frame-exact adherence where it was and costs
text match (−0.054) and FAD (+0.95), both significantly.

**The unconditional branch.** MusicGen as released gives its unconditional branch a constant melody; with a zero
melody there instead, as in training, the hold does the same against static λ = 3 with that branch: +0.100
(0.079 … 0.120) and +0.114 (0.090 … 0.137) frame-exact, −0.021 (−0.033 … −0.008) and +0.010 (−0.008 … +0.028)
offset removed (POP909 and real audio, 50 development clips each).

### 5.7 Held-out results

The rules of Sections 5.3 – 5.6 were generated once on the held-out melodies, 859 of POP909 and 656 from real
recordings (the tables are one seed; the intervals are over melodies; a second seed of the main runs follows
at the end of the section). Every rule, with its paired differences, is in
[`outputs/metrics/report.md`](../outputs/metrics/report.md).

![held-out results](figures/held_out.png)

Each mark is one rule on a full held-out set; the grey curve is the constant scale. Left: the two readings of
adherence against each other (up and to the right is better). Middle and right: each reading against the FAD
(up and to the left is better). The circled mark is the promotion hold with its defaults.

**POP909, 859 held-out melodies**

| | frame-exact | offset removed | full mix | timing | note accuracy | text match | production quality | SongEval | FAD ↓ |
|---|---|---|---|---|---|---|---|---|---|
| static λ = 1 (no guidance) | 0.888 | 0.905 | 0.786 | −80 ms | 0.665 | 0.328 | 7.40 | 2.47 | 2.45 |
| static λ = 1.5 | 0.857 | 0.956 | 0.915 | −150 ms | 0.781 | 0.369 | 7.64 | 2.59 | 2.74 |
| static λ = 2 | 0.831 | 0.964 | 0.941 | −170 ms | 0.805 | 0.370 | 7.69 | 2.64 | 3.08 |
| static λ = 3 (default) | 0.808 | 0.961 | 0.946 | −200 ms | 0.819 | 0.383 | 7.68 | 2.67 | 3.42 |
| static λ = 6 | 0.789 | 0.952 | 0.939 | −220 ms | 0.822 | 0.392 | 7.68 | 2.68 | 3.61 |
| the proposal: scale up with the step evidence | 0.812 | 0.962 | 0.946 | −190 ms | 0.813 | 0.380 | 7.68 | 2.66 | 3.40 |
| the proposal reversed: scale down with the step evidence | 0.877 | 0.940 | 0.872 | −120 ms | 0.755 | 0.346 | 7.55 | 2.51 | 2.51 |
| scale 1 while a melody change is 0.2 s ahead | 0.878 | 0.951 | 0.931 | −130 ms | 0.814 | 0.376 | 7.68 | 2.64 | 3.21 |
| promotion down with the step evidence | 0.886 | 0.945 | 0.871 | −120 ms | 0.787 | 0.365 | 7.67 | 2.61 | 2.43 |
| promotion hold without the share limit | 0.912 | 0.945 | 0.923 | −90 ms | 0.823 | 0.380 | 7.71 | 2.65 | 3.08 |
| … at random times (control) | 0.844 | 0.956 | 0.936 | −160 ms | 0.799 | 0.383 | 7.70 | 2.67 | 3.17 |
| **promotion hold** (defaults) | 0.912 | 0.948 | 0.933 | −100 ms | 0.824 | 0.379 | 7.70 | 2.66 | 3.29 |
| … with λ_hold = −1 | 0.936 | 0.953 | 0.938 | −80 ms | 0.823 | 0.375 | 7.66 | 2.65 | 3.39 |
| clipped CFG (one scale per candidate), λ = 6, clip 0.1 | 0.859 | 0.961 | 0.906 | −150 ms | 0.824 | 0.382 | 7.74 | 2.67 | 2.54 |

**Real-audio melodies, 656 held-out clips**

| | frame-exact | offset removed | full mix | timing | note accuracy | text match | production quality | SongEval | FAD ↓ |
|---|---|---|---|---|---|---|---|---|---|
| static λ = 1 (no guidance) | 0.740 | 0.753 | 0.528 | −30 ms | 0.368 | 0.362 | 7.26 | 2.37 | 1.84 |
| static λ = 1.5 | 0.712 | 0.890 | 0.649 | −110 ms | 0.488 | 0.403 | 7.60 | 2.51 | 1.86 |
| static λ = 2 | 0.660 | 0.905 | 0.674 | −140 ms | 0.515 | 0.411 | 7.65 | 2.53 | 2.19 |
| static λ = 3 (default) | 0.620 | 0.889 | 0.676 | −170 ms | 0.526 | 0.414 | 7.69 | 2.52 | 2.62 |
| static λ = 6 | 0.583 | 0.865 | 0.665 | −190 ms | 0.526 | 0.415 | 7.65 | 2.52 | 2.94 |
| the proposal: scale up with the step evidence | 0.628 | 0.891 | 0.676 | −160 ms | 0.524 | 0.415 | 7.68 | 2.54 | 2.58 |
| the proposal reversed: scale down with the step evidence | 0.761 | 0.850 | 0.612 | −70 ms | 0.459 | 0.381 | 7.41 | 2.42 | 1.87 |
| scale 1 while a melody change is 0.2 s ahead | 0.762 | 0.875 | 0.655 | −80 ms | 0.518 | 0.403 | 7.64 | 2.51 | 2.27 |
| promotion down with the step evidence | 0.765 | 0.866 | 0.609 | −70 ms | 0.490 | 0.403 | 7.59 | 2.48 | 1.65 |
| promotion hold without the share limit | 0.796 | 0.849 | 0.637 | −50 ms | 0.512 | 0.401 | 7.62 | 2.51 | 2.01 |
| … at random times (control) | 0.711 | 0.877 | 0.658 | −100 ms | 0.496 | 0.415 | 7.66 | 2.54 | 2.08 |
| **promotion hold** (defaults) | 0.758 | 0.889 | 0.673 | −90 ms | 0.522 | 0.414 | 7.67 | 2.55 | 2.39 |
| … with λ_hold = −1 | 0.806 | 0.884 | 0.670 | −60 ms | 0.526 | 0.408 | 7.60 | 2.50 | 2.49 |
| clipped CFG (one scale per candidate), λ = 6, clip 0.1 | 0.713 | 0.901 | 0.640 | −100 ms | 0.520 | 0.417 | 7.73 | 2.58 | 1.78 |

**The proposal's rule coincides with static CFG.** Scaling up with the step evidence differs from static λ = 3 by +0.004
and +0.008 frame-exact, by +0.001 and +0.002 with the offset removed, and by at most 0.006 on note accuracy and
text match (POP909 and real audio): the orange triangle sits on the λ = 3 point in every panel.

**Scaling down works through its placement.** Windows at random times lie on or next to the constant-scale
curve (grey crosses): they lower the average scale and little else. Placed before the changes of the melody,
windows of the same length leave the curve: a hold is +0.072 (0.068 … 0.076) frame-exact above its random
control on POP909 and +0.085 (0.078 … 0.092) on the real-audio melodies.

**Promotion hold against static λ = 3** (paired differences, 95 % intervals):

| | frame-exact | offset removed | full mix | note accuracy | text match | production quality | SongEval | FAD |
|---|---|---|---|---|---|---|---|---|
| POP909 | **+0.104** (0.099 … 0.109) | −0.013 (−0.015 … −0.010) | −0.013 (−0.017 … −0.010) | +0.005 (−0.001 … +0.010) | −0.003 (−0.008 … +0.001) | +0.02 (−0.00 … +0.05) | −0.01 (−0.02 … +0.01) | −0.13 (−0.23 … −0.03) |
| real audio | **+0.138** (0.131 … 0.146) | −0.000 (−0.005 … +0.005) | −0.003 (−0.007 … +0.000) | −0.004 (−0.010 … +0.002) | −0.000 (−0.005 … +0.005) | −0.02 (−0.06 … +0.00) | +0.02 (0.00 … 0.04) | −0.22 (−0.32 … −0.11) |

- **Time alignment.** The melody is 100 ms and 80 ms closer to its place in the input (timing −200 → −100 ms
  and −170 → −90 ms) and the frame-exact adherence rises by 10 and 14 points.
- **What guidance buys is kept.** Note accuracy, text match, production quality and SongEval are those of
  λ = 3 on both sets, and the FAD is slightly lower. With a second seed the differences that can be resolved
  are below one point (see the end of the section).
- **With the offset removed** the hold is level with λ = 3 on the real-audio melodies and 1.3 points below it
  on POP909, where the full-mix similarity falls by as much. Against λ = 2, the best constant scale in that
  reading, it is 1.6 points lower on both sets and 8 and 10 points higher frame-exact.
- **No constant scale reaches this frame-exact adherence.** The best one is no guidance at all, and the hold is
  above it on every measure but the FAD: +0.024 (0.019 … 0.029) and +0.019 (0.008 … 0.030) frame-exact, +0.044
  and +0.136 offset removed, +0.16 and +0.15 note accuracy, +0.052 text match on both, +0.31 and +0.40
  production quality. Against λ = 1.5, the constant scale that balances the two readings best: +0.055 and
  +0.047 frame-exact, −0.007 and −0.001 offset removed, and more full-mix similarity (+0.018, +0.023), note
  accuracy (+0.043, +0.034), text match (+0.010, +0.011), production quality (+0.06, +0.07) and SongEval
  (+0.07, +0.03), all significant; λ = 1.5 has the lower FAD, by 0.55 and 0.53.

**The limit on the share, and the scale during the hold.** Without the limit the hold loses 4 points of
offset-removed adherence on the real-audio melodies (0.849), as it did on the development clips. The limit
gives them back (+0.040, 0.034 … 0.045) for 3.8 points frame-exact, and changes little on POP909 (+0.004
offset removed, +0.010 full mix, the same frame-exact adherence). With less of the promotion held, the FAD
moves back towards that of λ = 3 (+0.21 and +0.38, both significant). λ_hold = −1 adds 2.4 and 4.7 points
frame-exact at +0.004 and −0.005 with the offset removed, and costs production quality (−0.05 and −0.06) and
text match (−0.005 and −0.006), all significant: a setting for when time alignment matters most.

**Only the promotion.** In the same windows (0.2 s, no limit on the share), a promotion scale of 0 against a
whole scale of 1 gains 3.4 and 3.5 points frame-exact (0.030 … 0.038 and 0.028 … 0.041) and lowers the FAD
(−0.13 and −0.26), at −0.006 and −0.026 with the offset removed. With the limit on the share, the hold is
ahead of the whole-scale windows in one reading and level in the other on each set: +0.035 frame-exact
(0.030 … 0.039) at −0.003 offset removed on POP909; −0.003 frame-exact (not significant) at +0.014 offset
removed (0.010 … 0.018), +0.017 full mix and +0.010 text match on the real-audio melodies.

**The melody as criterion.** The step evidence in place of the melody — the proposal's statistic, reversed and
applied to the promotion — reaches a similar frame-exact adherence (0.886 and 0.765) with less of the melody:
against the hold, −0.004 and −0.023 offset removed, −0.061 and −0.063 full-mix similarity, −0.037 and −0.032
note accuracy, and −0.015 and −0.010 text match (all significant). The evidence is high at more positions than
the moments before a change. What it buys instead is a lower FAD, next paragraph.

**Rules that limit the promotion lower the FAD.** Two rules that limit the promotion without reading the
melody are behind the hold in time alignment and change what guidance costs:

- *Promotion down with the step evidence* has, in this seed, the FAD of no guidance (2.43 against 2.45; 1.65
  against 1.84, −0.19, −0.30 … −0.08) with most of what guidance buys: against λ = 1, +0.040 and +0.113
  offset-removed adherence, +0.12 note accuracy on both sets, +0.037 and +0.042 text match, +0.27 and +0.33
  production quality.
- *Clipped CFG*, one scale per candidate, is static λ = 2 with a lower FAD (−0.54, −0.65 … −0.42, and −0.41,
  −0.51 … −0.29): the same offset-removed adherence (−0.003 on both), +0.029 and +0.053 frame-exact, more text
  match (+0.012, +0.007) and production quality (+0.05, +0.08), and 3 points less full-mix similarity.

In the right-hand panels both (the purple left-pointing triangle and the yellow square) lie above and to the
left of the constant-scale curve. They do not combine with the hold into something better than either
(Section 5.6).

**A second seed.** The default, no guidance and the rule were generated a second time on both held-out
sets. Both seeds pooled (1718 and 1312 clips):

| | POP909: frame-exact | offset removed | note accuracy | text match | FAD | real audio: frame-exact | offset removed | note accuracy | text match | FAD |
|---|---|---|---|---|---|---|---|---|---|---|
| static λ = 1 | 0.890 | 0.906 | 0.666 | 0.330 | 2.39 | 0.742 | 0.758 | 0.371 | 0.362 | 1.82 |
| static λ = 3 | 0.808 | 0.961 | 0.819 | 0.384 | 3.46 | 0.619 | 0.889 | 0.528 | 0.416 | 2.56 |
| **promotion hold** | 0.912 | 0.948 | 0.822 | 0.380 | 3.29 | 0.760 | 0.888 | 0.521 | 0.414 | 2.36 |

Promotion hold against static λ = 3, POP909: +0.104 frame-exact (0.100 … 0.108), −0.013 offset removed
(−0.015 … −0.011), −0.014 full mix, +0.003 note accuracy (−0.001 … +0.007), −0.004 text match
(−0.007 … −0.001), no difference in production quality or SongEval, FAD −0.17 (−0.24 … −0.10). Real audio:
+0.140 frame-exact (0.134 … 0.147), −0.001 offset removed (−0.005 … +0.003), −0.005 full mix (−0.008 … −0.001),
−0.007 note accuracy (−0.011 … −0.002), −0.002 text match (−0.006 … +0.001), no difference in production
quality, +0.02 SongEval, FAD −0.20 (−0.28 … −0.13). The second seed alone gives +0.104 / −0.013 and
+0.143 / −0.001. The two readings of adherence are reproduced to the third decimal; what twice the clips add
are costs of less than one point: 0.4 points of text match on POP909, 0.7 points of note accuracy and 0.5
points of full-mix similarity on the real-audio melodies. Against no guidance the hold is again higher
frame-exact on both sets (+0.022, 0.018 … 0.026, and +0.018, 0.010 … 0.027).

### 5.8 The larger model

`facebook/musicgen-melody-large` (3.3 B parameters), with the settings chosen on the smaller model. On the two
held-out sets (859 and 656 melodies, one seed):

| | POP909: frame-exact | offset removed | timing | note accuracy | text match | FAD | real audio: frame-exact | offset removed | timing | note accuracy | text match | FAD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static λ = 1 | 0.889 | 0.913 | −80 ms | 0.668 | 0.341 | 2.28 | 0.737 | 0.762 | −40 ms | 0.357 | 0.368 | 1.77 |
| static λ = 3 | 0.815 | 0.970 | −200 ms | 0.802 | 0.386 | 3.24 | 0.638 | 0.920 | −150 ms | 0.502 | 0.418 | 2.33 |
| **promotion hold** (defaults) | 0.900 | 0.954 | −100 ms | 0.801 | 0.382 | 3.19 | 0.752 | 0.896 | −90 ms | 0.494 | 0.414 | 2.20 |

Promotion hold against static λ = 3: +0.085 (0.081 … 0.089) and +0.114 (0.108 … 0.120) frame-exact, −0.016
(−0.018 … −0.014) and −0.024 (−0.028 … −0.020) offset removed, −0.017 and −0.016 full mix; note accuracy
−0.001 (not significant) and −0.008 (−0.014 … −0.001), text match −0.004 on both (not significant),
production quality −0.01 (not significant) and −0.05 (−0.08 … −0.01), FAD −0.05 (not significant) and −0.13
(−0.22 … −0.03). Against no guidance it is again higher frame-exact (+0.011, 0.006 … 0.017, and +0.016,
0.005 … 0.027) and on every other measure but the FAD. The rule transfers with its settings unchanged: the
larger model has the same early start and the hold takes back the same share of it (100 of 120 ms, 60 of
110 ms). With the offset removed the larger model gains more from guidance than the smaller one (0.970 and
0.920 at λ = 3), and the hold gives up more of it: 1.6 and 2.4 points.

More rules on the 50 development melodies of POP909:

| | frame-exact | offset removed | full mix | timing | note accuracy | text match | production quality | FAD (50 clips) |
|---|---|---|---|---|---|---|---|---|
| static λ = 1 | 0.875 | 0.904 | 0.798 | −80 ms | 0.664 | 0.355 | 7.50 | 2.61 |
| static λ = 1.5 | 0.842 | 0.957 | 0.917 | −150 ms | 0.770 | 0.360 | 7.63 | 3.01 |
| static λ = 2 | 0.809 | 0.973 | 0.945 | −180 ms | 0.784 | 0.359 | 7.69 | 3.34 |
| static λ = 3 | 0.798 | 0.962 | 0.949 | −200 ms | 0.810 | 0.376 | 7.67 | 3.79 |
| the proposal: scale up with the step evidence | 0.806 | 0.971 | 0.955 | −190 ms | 0.781 | 0.376 | 7.68 | 3.74 |
| clipped CFG, λ = 6, clip 0.1 | 0.847 | 0.970 | 0.892 | −150 ms | 0.802 | 0.361 | 7.78 | 2.72 |
| **promotion hold** (defaults) | 0.890 | 0.951 | 0.935 | −110 ms | 0.800 | 0.366 | 7.70 | 3.33 |
| … with λ_hold = −1 | 0.901 | 0.954 | 0.941 | −90 ms | 0.810 | 0.360 | 7.58 | 3.58 |

The larger model has the same offset (200 ms early at λ = 3) and the rules do the same to it. The proposal's
rule is again a constant scale in effect: no measure separates it from static λ = 2 (0.806 / 0.971 against
0.809 / 0.973), and from static λ = 3 it differs by less than 0.01 in adherence and by −0.030 in note accuracy.
Promotion hold against static λ = 3: +0.092 frame-exact (0.071 … 0.112), −0.011 offset
removed (−0.021 … −0.002), no significant difference in note accuracy, text match or per-clip quality, FAD
−0.46 (−0.79 … −0.08). Clipped CFG is static λ = 2 with a FAD lower by 0.62 (−1.13 … −0.10) and 5 points
less full-mix similarity.

The same model on the 50 real-audio development melodies:

| | frame-exact | offset removed | full mix | timing | note accuracy | text match | production quality |
|---|---|---|---|---|---|---|---|
| static λ = 1 | 0.762 | 0.778 | 0.556 | −30 ms | 0.360 | 0.380 | 7.23 |
| static λ = 1.5 | 0.719 | 0.897 | 0.648 | −90 ms | 0.448 | 0.402 | 7.58 |
| static λ = 3 | 0.634 | 0.909 | 0.673 | −150 ms | 0.484 | 0.405 | 7.76 |
| **promotion hold** (defaults) | 0.739 | 0.901 | 0.658 | −80 ms | 0.465 | 0.422 | 7.70 |

Promotion hold against static λ = 3: +0.105 frame-exact (0.083 … 0.129), −0.008 offset removed
(−0.022 … +0.009), −0.015 full mix (−0.029 … −0.001), no significant difference in note accuracy, text match
or per-clip quality. On these 50 clips its frame-exact adherence is not distinguishable from that of no
guidance (−0.022, −0.056 … +0.013), which it exceeds by 12 points with the offset removed.

## 6. The hold on separate scales for text and melody

Sections 4 and 5 use one scale for the whole condition, text and melody together: the proposal's setting and
MusicGen's default. With a third forward pass the two conditions can be guided with separate scales. This
section asks what separate constant scales trade (6.1), and whether the promotion hold, taken unchanged from
Section 5 and applied to the melody term only, does the same there (6.2).

### 6.1 Separate constant scales

One scale multiplies two kinds of evidence. A third forward pass with the text but without the melody splits
them ([`src/infer_dual_cfg.py`](../src/infer_dual_cfg.py)):

```
log p~ = log p_0 + λ_text · (log p_t − log p_0) + λ_melody · (log p_tm − log p_t)
```

`p_tm`: text and melody, `p_t`: text only, `p_0`: unconditional; equal scales are Eq. (1). 50 development
melodies, 20 pairs of scales; the outlined cells are the joint scale:

![separate scales](figures/separate_scales.png)

- **The two controls compete.** More text guidance raises the text match and lowers the melody (full-mix
  similarity 0.93 → 0.80 at λ_melody = 1.5); more melody guidance does the opposite (text match 0.42 → 0.38
  at λ_text = 3).
- **The audio-quality cost of guidance is a cost of the melody scale.** The FAD rises steeply with λ_melody
  and falls with λ_text. The melody timing also depends on λ_melody alone.
- **A joint scale cannot choose the balance.** Against joint λ = 2, the pair λ_text = 6, λ_melody = 2 has
  +0.045 text match and −1.06 FAD (both intervals exclude zero) and the same per-clip quality, at −0.012
  offset-removed adherence and −0.063 full-mix similarity. A joint scale with a comparable text match
  (λ = 6 … 10) has a FAD of 3.6 – 3.9 instead of 2.3.

The held-out sets confirm it with tight intervals (paired differences to the joint scale λ = 2):

| | melody adherence, offset removed | full mix | note accuracy | text match | production quality | FAD |
|---|---|---|---|---|---|---|
| POP909, λ_text = 3, λ_melody = 2 | −0.001 (−0.003 … +0.002) | −0.014 | −0.008 | +0.021 (+0.016 … +0.027) | +0.01 | −0.50 (−0.60 … −0.39) |
| POP909, λ_text = 6, λ_melody = 2 | −0.012 (−0.014 … −0.009) | −0.064 | −0.061 | +0.045 (+0.039 … +0.051) | −0.00 | −1.03 (−1.14 … −0.89) |
| real audio, λ_text = 3, λ_melody = 2 | −0.005 (−0.009 … −0.001) | −0.009 | −0.008 | +0.014 (+0.008 … +0.020) | +0.02 | −0.17 (−0.27 … −0.06) |
| real audio, λ_text = 6, λ_melody = 2 | −0.014 (−0.018 … −0.009) | −0.047 | −0.049 | +0.028 (+0.022 … +0.034) | +0.01 | −0.45 (−0.55 … −0.32) |

Giving the melody a scale of 2 and the text a scale of 3 keeps the melody adherence of joint λ = 2 and has a
better text match and a FAD lower by 0.5 on POP909 (2.58 against 3.08). No joint scale reaches this: the joint
scale with the same text match (λ = 6) has a FAD of 3.61.

The FAD cost of guidance sits in the melody term, and the melody term is also where the hold acts. Whether the
two combine is the question of Section 6.2.

### 6.2 The hold on the melody term

The hold of Section 5.5, with the same settings (hold 0.2 s, share 0.5, λ_hold = 0), on the promotion of the
melody term; the text guidance is left alone ([`src/infer_dual_hold_cfg.py`](../src/infer_dual_hold_cfg.py)):

```
d_text = log p_t − log p_0,    d_melody = log p_tm − log p_t

log p~(a) = log p_tm(a) + (λ_text − 1) · d_text(a)
            + (λ_t − 1) · max(d_melody(a), 0) + (λ_melody − 1) · min(d_melody(a), 0)

λ_t = λ_hold   if the conditioning melody changes pitch class within the next `hold` seconds
λ_t = λ_melody everywhere else
```

With λ_text = λ_melody and no hold this is Eq. (1).

**Development melodies** (50 POP909 clips). λ_text = 3 and λ_melody = 2: 0.931 frame-exact, 0.941 offset
removed, text match 0.394, FAD 2.59. Against the same separate scales without the hold: +0.119 frame-exact
(0.102 … 0.136), −0.016 offset removed (−0.025 … −0.006), −0.44 FAD (−0.68 … −0.12). The hold does on the
melody term what it does on the joint scale, and keeps the lower FAD of the smaller melody scale (−0.83 against
the joint hold, −1.25 … −0.36).

**Held-out sets** (one seed; the first three rows are those of Section 5.7):

| | frame-exact | offset removed | full mix | timing | note accuracy | text match | production quality | SongEval | FAD ↓ |
|---|---|---|---|---|---|---|---|---|---|
| *POP909, 859 melodies* | | | | | | | | | |
| static λ = 1 (no guidance) | 0.888 | 0.905 | 0.786 | −80 ms | 0.665 | 0.328 | 7.40 | 2.47 | 2.45 |
| static λ = 3 (default) | 0.808 | 0.961 | 0.946 | −200 ms | 0.819 | 0.383 | 7.68 | 2.67 | 3.42 |
| promotion hold (joint scale) | 0.912 | 0.948 | 0.933 | −100 ms | 0.824 | 0.379 | 7.70 | 2.66 | 3.29 |
| separate scales: text 3, melody 2 | 0.834 | 0.964 | 0.928 | −170 ms | 0.797 | 0.392 | 7.70 | 2.65 | 2.58 |
| **separate scales + promotion hold**: text 3, melody 2 | 0.937 | 0.949 | 0.912 | −70 ms | 0.795 | 0.396 | 7.66 | 2.63 | 2.48 |
| separate scales + promotion hold: text 3, melody 3 | 0.909 | 0.950 | 0.931 | −100 ms | 0.817 | 0.385 | 7.69 | 2.67 | 3.11 |
| *real audio, 656 melodies* | | | | | | | | | |
| static λ = 1 (no guidance) | 0.740 | 0.753 | 0.528 | −30 ms | 0.368 | 0.362 | 7.26 | 2.37 | 1.84 |
| static λ = 3 (default) | 0.620 | 0.889 | 0.676 | −170 ms | 0.526 | 0.414 | 7.69 | 2.52 | 2.62 |
| promotion hold (joint scale) | 0.758 | 0.889 | 0.673 | −90 ms | 0.522 | 0.414 | 7.67 | 2.55 | 2.39 |
| separate scales: text 3, melody 2 | 0.666 | 0.900 | 0.665 | −130 ms | 0.507 | 0.425 | 7.67 | 2.53 | 2.02 |
| **separate scales + promotion hold**: text 3, melody 2 | 0.840 | 0.872 | 0.641 | −40 ms | 0.494 | 0.428 | 7.62 | 2.51 | 1.75 |
| separate scales + promotion hold: text 3, melody 3 | 0.766 | 0.886 | 0.665 | −80 ms | 0.520 | 0.420 | 7.67 | 2.54 | 2.25 |

With λ_text = 3, λ_melody = 2 and the hold on the melody term, three things come together:

- *Time alignment at the level of the strongest joint holds:* 0.937 and 0.840 frame-exact, the melody 70 and
  40 ms early (the joint hold with λ_hold = −1 has 0.936 and 0.806). Against the same scales without the hold:
  +0.102 (0.098 … 0.107) and +0.174 (0.166 … 0.182) frame-exact at −0.015 and −0.028 with the offset removed.
- *A FAD at or near that of no guidance:* 2.48 against 2.45 and 1.75 against 1.84 in the tables; over two
  seeds 2.51 against 2.39 on POP909 (+0.12, 0.03 … 0.22) and 1.73 against 1.82 on real audio (−0.08,
  −0.17 … +0.02). Against no guidance it gains on every other measure, all significant: +0.048 and +0.100
  frame-exact, +0.044 and +0.119 offset removed, +0.13 note accuracy on both sets, +0.068 and +0.066 text
  match, +0.26 and +0.36 production quality, +0.17 and +0.15 SongEval.
- *A text match at or above that of joint λ = 6* (0.396 against 0.392, and 0.428 against 0.415).

Against the joint hold it trades melody for text and FAD: +0.025 and +0.081 frame-exact, ±0.000 and −0.017
offset removed, −0.021 and −0.032 full-mix similarity, −0.029 and −0.028 note accuracy, +0.016 and +0.014 text
match, −0.04 and −0.05 production quality, and a FAD lower by 0.81 and 0.65. Against static λ = 3: +0.128 and
+0.219 frame-exact, −0.012 and −0.017 offset removed, −0.034 and −0.035 full mix, −0.025 and −0.032 note
accuracy, +0.013 and +0.014 text match, FAD −0.94 and −0.87. With equal scales (3, 3) the hold on the melody
term is the joint hold with a slightly better text match (+0.006 on both sets) and FAD (−0.19, −0.15).

**A second seed** of the separate scales with the hold (text 3, melody 2), both seeds pooled (1718 and 1312
clips), next to the pooled rows of Section 5.7:

| | POP909: frame-exact | offset removed | note accuracy | text match | FAD | real audio: frame-exact | offset removed | note accuracy | text match | FAD |
|---|---|---|---|---|---|---|---|---|---|---|
| static λ = 1 | 0.890 | 0.906 | 0.666 | 0.330 | 2.39 | 0.742 | 0.758 | 0.371 | 0.362 | 1.82 |
| static λ = 3 | 0.808 | 0.961 | 0.819 | 0.384 | 3.46 | 0.619 | 0.889 | 0.528 | 0.416 | 2.56 |
| promotion hold (joint scale) | 0.912 | 0.948 | 0.822 | 0.380 | 3.29 | 0.760 | 0.888 | 0.521 | 0.414 | 2.36 |
| **separate scales + promotion hold** | 0.938 | 0.949 | 0.796 | 0.395 | 2.51 | 0.839 | 0.873 | 0.496 | 0.427 | 1.73 |

**Answer to question 4.** Yes. Applied unchanged to the melody term of separate scales, the hold puts the melody
back in time as it does on the joint scale (+0.102 and +0.174 frame-exact against the same scales without
it), and the two changes add up: the smaller melody scale brings the FAD to that of no guidance and the text
scale keeps the text match above that of λ = 3. The price, against the joint hold, is about 3 points of note
accuracy and 2 – 3 points of full-mix similarity.

## 7. Conclusions

**1. A constant scale.** MusicGen as released has a trade-off between control and distance to real music, and
it is lopsided: melody adherence, text match and per-clip quality saturate between λ = 1.5 and 2, while the
FAD keeps rising, so the default λ = 3 pays FAD for almost nothing. Read frame by frame, guidance even lowers
melody adherence, because the guided melody starts about one conditioning frame early.

**2. A local scale.**

- *Direction.* Raising the scale where a local signal is high — the proposal's rule — does nothing a constant
  scale does not do: on the development and held-out sets of both benchmarks it coincides with static λ = 3,
  on the larger model with a constant scale between 2 and 3. Guidance is already saturated where it matters.
  Lowering the scale changes the outcome, and only through where it is lowered: the same reductions at random
  positions are a smaller constant scale.
- *Criterion.* The best criterion is the melody itself: the positions just before the conditioning melody
  changes, which is where guidance makes the next note start early. Criteria computed inside the sampling step
  (step evidence, uncertainty) find these positions less sharply and take more of the melody and of the text
  match away; the codebook and the position in the clip do not find them.
- *Object.* Guidance does two things at a step: it promotes the candidates the condition favours and suppresses
  those it disfavours. The early start is made by the promotion, most of the rest by the suppression, so only
  the promotion scale should be local.
- *Result.* Holding the promotion back for up to 0.2 s before a change of the melody (at most half the ending
  note) raises the frame-exact melody adherence by 0.104 on POP909 and 0.138 on real-audio melodies against
  static λ = 3, to a level no constant scale reaches, and keeps the note accuracy, text match and per-clip
  quality of λ = 3 to within one point, with a slightly lower FAD. With the constant offset removed it is
  level with λ = 3 on real audio and 0.013 below on POP909. A local scale therefore **helps where the question
  is time alignment, and costs between nothing and 1.3 points where the question is the melody up to a
  shift** (larger model on the same held-out sets: +0.085 and +0.114 frame-exact, 1.6 and 2.4 points with the
  offset removed).
- *A second use.* Rules that bound the promotion per candidate (clipped CFG) or lower it with the step
  evidence fix the timing less well than the hold, or not at all, but lower the FAD at a given adherence:
  this is where the proposal's statistic is useful, in the reverse direction and on the promotion only.

**3. Separate scales for text and melody.** They are worth the third forward pass: the two controls compete,
the FAD cost belongs to the melody scale, and (λ_text 3, λ_melody 2) has the melody adherence of joint λ = 2
with a better text match and a FAD lower by 0.5 and 0.2. The hold on the melody term of these scales combines
the two findings: a FAD at or near that of no guidance (+0.12 on POP909 and −0.08 on real audio over two
seeds), with more of everything else than no guidance has, a frame-exact adherence of 0.938 and 0.839 and a
better text match than λ = 3; it gives up 1.2 and 1.5 points of offset-removed adherence and 2.3 and 3.2
points of note accuracy against λ = 3.

**4. The rule.** Promotion hold is Eq. (1) with one position-dependent scale and three numbers that were set
on 50 development melodies and held on two held-out sets and on the larger model:

| use | setting |
|---|---|
| default | `hold`: λ = 3, hold 0.2 s, share 0.5, λ_hold = 0 |
| time alignment matters most | λ_hold = −1 (+2 to +5 points frame-exact, −0.05 production quality) |
| text match and FAD matter | `dual_hold`: λ_text = 3, λ_melody = 2, the same hold on the melody term (three forward passes; FAD at or near that of no guidance, +0.012 text match, −1.2 to −1.5 points offset removed against λ = 3) |
| the melody up to a shift at a lower FAD; does not read the melody | clipped CFG (λ = 6, clip 0.1), in `src/exploration/` |

**Scope.**

- The gain is a gain in time alignment. If a constant shift of the melody does not matter for the use, a
  constant scale of 1.5 – 2 (or clipped CFG) is as good as any local rule found here.
- The rule reads the melody condition, so it applies to melody-conditioned generation; for other conditions
  the criterion would have to come from the sampling step, where the step evidence is the best candidate found.
- The early start has a cause in the released checkpoint (Section 3). A model trained with an aligned melody
  might not need the hold; the finding that promotion and suppression do different jobs does not depend on it.
- Two seeds on the held-out sets for the default, no guidance, the hold and its separate-scale variant, one seed for every other
  rule (the intervals are over melodies; four seeds on the development clips agree). The larger model was
  run on the held-out sets with one seed and three settings. 10 s clips, automatic measures only. No listening
  test was run.
