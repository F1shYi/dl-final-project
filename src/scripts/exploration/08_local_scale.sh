#!/usr/bin/env bash
# docs/exploration/09_local_scale.md -- a guidance scale that is local: per position, per candidate, joint or on
# the melody term. MusicGen as released, 50 development melodies (POP909) and 50 real-audio melodies (Song
# Describer), one seed. The blocks are the rounds in the order they were run; every run is listed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
QUEUE="$(mktemp)"
export ACFG_WORKERS_PER_GPU="${ACFG_WORKERS_PER_GPU:-2}"

# ---------------------------------------------------------------- round A: knock-outs, reversed rule, per candidate
RUN=("${PY[@]}" -W ignore -m eval.run_pop909 --split explore)
# static CFG with the full trace (a local rule with equal scales is static CFG)
"${RUN[@]}" --method local --set signal=evidence lo=0.0 hi=1.0 --grid lam_lo=1.0 --set lam_hi=1.0 --queue "$QUEUE"
for lam in 1.5 2.0 3.0 6.0; do "${RUN[@]}" --method local --set signal=evidence lo=0.0 hi=1.0 lam_lo=$lam lam_hi=$lam --queue "$QUEUE"; done
# 2a knock-outs around the changes of the conditioning melody (scale lo inside the window, hi outside)
for w in "lo=1,hi=3,pre=0.3,post=0" "lo=1,hi=3,pre=0.15,post=0" "lo=3,hi=1,pre=0.3,post=0" "lo=3,hi=1,pre=0,post=0.3" \
         "lo=1,hi=3,pre=0,post=0.3" "lo=3,hi=1,pre=0.15,post=0.15"; do
    "${RUN[@]}" --method scheduled --schedule window "$w" --queue "$QUEUE"
done
for w in "lo=1,hi=3,pre=0.3,post=0" "lo=3,hi=1,pre=0.3,post=0"; do "${RUN[@]}" --method scheduled --schedule random "$w" --queue "$QUEUE"; done
# the proposal's rule reversed on the released model (tau at q75 / q90 / q95 / q99 of s_t)
"${RUN[@]}" --method capped --grid lambda_max=3.0,6.0 tau=0.07/0.042/0.026/0.021,0.19/0.1/0.05/0.036,0.32/0.17/0.078/0.051,0.88/0.42/0.18/0.11 --queue "$QUEUE"
# per-candidate scales: by evidence magnitude, by sign, by plausibility
"${RUN[@]}" --method clipped --grid cfg_coef=2.0,3.0,6.0,10.0 clip=0.0,0.1,0.25,0.5,1.0 --queue "$QUEUE"
for pair in "3.0 1.0" "1.5 3.0" "2.0 3.0" "3.0 1.5" "3.0 2.0" "1.0 6.0" "6.0 1.0" "2.0 6.0" "1.5 6.0"; do
    set -- $pair; "${RUN[@]}" --method split --set lam_up=$1 lam_down=$2 --queue "$QUEUE"
done
"${RUN[@]}" --method plausible --grid cfg_coef=3.0,6.0 alpha=0.001,0.01,0.1,0.3 --queue "$QUEUE"
# sharpening control and per-codebook scales
"${RUN[@]}" --method static --grid cfg_coef=1.0,1.5,2.0,3.0 temp=0.8,0.9 --queue "$QUEUE"
"${RUN[@]}" --method static --grid cfg_coef=3/2/1.5/1,1/1.5/2/3,6/3/1.5/1,3/3/1/1 --queue "$QUEUE"

# ---------------------------------------------------------------- traced constant separate scales
# separate scales with the full trace (a local rule with equal scales is DualCFG): (lam_text, lam_melody)
for pair in "3.0 1.5" "3.0 2.0" "3.0 3.0" "6.0 2.0" "6.0 3.0"; do
    set -- $pair; "${RUN[@]}" --method duallocal --set term=melody signal=evidence lo=0.0 hi=1.0 lam_text=$1 lam_lo=$2 lam_hi=$2 --queue "$QUEUE"
done

# ---------------------------------------------------------------- round B: local melody scale, entropy, controls
# ---- separate scales, the melody scale local (text scale 3) ----
M75=0.074/0.043/0.025/0.019; M90=0.22/0.12/0.055/0.035; M95=0.41/0.21/0.091/0.053; M99=1.0/0.58/0.24/0.12   # quantiles of KL(p_tm || p_t)
E25=1.98/2.95/3.36/3.62; E75=3.67/4.4/4.69/4.96                                                               # quantiles of H(p_tm)
DL=("${RUN[@]}" --method duallocal --set term=melody lam_text=3.0)
for hi in $M75 $M95; do "${DL[@]}" signal=evidence lo=0.0 hi=$hi lam_lo=1.0 lam_hi=3.0 --queue "$QUEUE"; done          # up with the melody evidence
"${DL[@]}" signal=evidence lo=0.0 hi=$M75 lam_lo=1.0 lam_hi=6.0 --queue "$QUEUE"
for hi in $M75 $M90 $M95 $M99; do "${DL[@]}" signal=evidence lo=0.0 hi=$hi lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"; done  # down with it
"${DL[@]}" signal=evidence lo=0.0 hi=$M90 lam_lo=6.0 lam_hi=1.0 --queue "$QUEUE"
"${DL[@]}" signal=entropy lo=$E25 hi=$E75 lam_lo=1.0 lam_hi=3.0 --queue "$QUEUE"                                        # up / down with the uncertainty
"${DL[@]}" signal=entropy lo=$E25 hi=$E75 lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"
for w in "lo=1,hi=3,pre=0.3,post=0" "lo=1,hi=3,pre=0.2,post=0" "lo=1,hi=3,pre=0.4,post=0" "lo=1.5,hi=3,pre=0.3,post=0" \
         "lo=3,hi=1,pre=0.3,post=0" "lo=1,hi=2,pre=0.3,post=0"; do
    "${RUN[@]}" --method dualscheduled --set lam_text=3.0 --schedule window "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method dualscheduled --set lam_text=3.0 --schedule random "lo=1,hi=3,pre=0.3,post=0" --queue "$QUEUE"
"${RUN[@]}" --method dualscheduled --set lam_text=6.0 --schedule window "lo=1,hi=3,pre=0.3,post=0" --queue "$QUEUE"
# the text scale local instead (melody scale 2): up / down with the text evidence KL(p_t || p_0)
T90=0.029/0.021/0.017/0.015
"${RUN[@]}" --method duallocal --set term=text lam_melody=2.0 signal=evidence lo=0.0 hi=$T90 lam_lo=1.0 lam_hi=6.0 --queue "$QUEUE"
"${RUN[@]}" --method duallocal --set term=text lam_melody=2.0 signal=evidence lo=0.0 hi=$T90 lam_lo=6.0 lam_hi=1.0 --queue "$QUEUE"
# per-candidate bound on the melody evidence, text scale constant
"${RUN[@]}" --method dualclipped --set lam_text=3.0 --grid lam_melody=2.0,3.0,6.0 clip=0.0,0.1,0.25 --queue "$QUEUE"
"${RUN[@]}" --method dualclipped --set lam_text=6.0 --grid lam_melody=3.0,6.0 clip=0.0,0.1 --queue "$QUEUE"
# ---- joint scale: more position-level criteria ----
J25=1.78/2.85/3.3/3.55; J75=3.49/4.29/4.58/4.84                                                                # quantiles of H(p_c)
"${RUN[@]}" --method local --set signal=entropy lo=$J25 hi=$J75 lam_lo=1.0 lam_hi=3.0 --queue "$QUEUE"
"${RUN[@]}" --method local --set signal=entropy lo=$J25 hi=$J75 lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"
"${RUN[@]}" --method local --set signal=entropy lo=$J25 hi=$J75 lam_lo=1.5 lam_hi=4.5 --queue "$QUEUE"
"${RUN[@]}" --method local --set signal=entropy lo=$J25 hi=$J75 lam_lo=4.5 lam_hi=1.5 --queue "$QUEUE"
for w in "lo=1,hi=3,pre=0.2,post=0" "lo=1,hi=3,pre=0.4,post=0" "lo=1.5,hi=3,pre=0.3,post=0" "lo=1,hi=6,pre=0.3,post=0" "lo=1,hi=2,pre=0.3,post=0" \
         "lo=1,hi=3,pre=0.3,post=0.1"; do
    "${RUN[@]}" --method scheduled --schedule window "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method scheduled --schedule shuffle "capped/lambda_max=3,tau=0.19_0.1_0.05_0.036" --queue "$QUEUE"     # same lambda_t, shuffled over time
"${RUN[@]}" --method scheduled --schedule codebook "capped/lambda_max=3,tau=0.19_0.1_0.05_0.036" --queue "$QUEUE"    # same mean per codebook
"${RUN[@]}" --method static --grid cfg_coef=1/2/3/4,1.5/2/2.5/3,1/1/3/3,1/3/3/3,2/3/3/3 --queue "$QUEUE"            # per-codebook scales

# ---------------------------------------------------------------- round C: scales below 1
# hold guidance back before a change of the melody (scale lo <= 1), release it at the change (scale peak)
for w in "lo=0.5,hi=3,pre=0.3,post=0" "lo=0,hi=3,pre=0.3,post=0" "lo=0,hi=3,pre=0.2,post=0" "lo=0,hi=3,pre=0.15,post=0" \
         "lo=1,hi=3,pre=0.3,post=0.15,peak=6" "lo=0,hi=3,pre=0.3,post=0.15,peak=6" "lo=0.5,hi=3,pre=0.3,post=0.15,peak=6" \
         "lo=0,hi=3,pre=0.15,post=0.15,peak=6" "lo=0,hi=2,pre=0.3,post=0.15,peak=4" "lo=1,hi=1,pre=0.3,post=0.15,peak=6"; do
    "${RUN[@]}" --method scheduled --schedule window "$w" --queue "$QUEUE"
done
for w in "lo=1,hi=3,pre=0.3,post=0" "lo=0,hi=3,pre=0.3,post=0"; do "${RUN[@]}" --method scheduled --schedule cwindow "$w" --queue "$QUEUE"; done
# the same idea without knowing the melody: the scale falls below 1 where the step evidence is high
for hi in 0.07/0.042/0.026/0.021 0.19/0.1/0.05/0.036 0.32/0.17/0.078/0.051; do
    "${RUN[@]}" --method local --set signal=evidence lo=0.0 hi=$hi lam_lo=3.0 lam_hi=0.0 --queue "$QUEUE"
done
"${RUN[@]}" --method local --set signal=evidence lo=0.0 hi=0.19/0.1/0.05/0.036 lam_lo=3.0 lam_hi=0.5 --queue "$QUEUE"
# ... and per candidate: favoured candidates are demoted (lam_up < 1), disfavoured ones suppressed
"${RUN[@]}" --method split --grid lam_up=0.5,0.0 lam_down=3.0,6.0 --queue "$QUEUE"
# separate scales (text scale 3): hold and release on the melody scale
for w in "lo=0,hi=3,pre=0.3,post=0" "lo=0.5,hi=3,pre=0.3,post=0" "lo=0,hi=3,pre=0.3,post=0.15,peak=6"; do
    "${RUN[@]}" --method dualscheduled --set lam_text=3.0 --schedule window "$w" --queue "$QUEUE"
done

# ---------------------------------------------------------------- round D: promotion only; finer grids
Q75=0.07/0.042/0.026/0.021; Q90=0.19/0.1/0.05/0.036; Q95=0.32/0.17/0.078/0.051                       # quantiles of s_t
J10=1.1/2.13/2.6/2.82; J25=1.78/2.85/3.3/3.55; J50=2.67/3.61/3.98/4.25; J75=3.49/4.29/4.58/4.84; J90=4.2/4.82/5.04/5.31   # of H(p_c)
E25=1.98/2.95/3.36/3.62; E75=3.67/4.4/4.69/4.96
# promotion held back before a change of the melody, suppression kept everywhere
for w in "lo=1,hi=3,pre=0.3,post=0" "lo=1,hi=3,pre=0.2,post=0" "lo=0.5,hi=3,pre=0.3,post=0" "lo=0,hi=3,pre=0.3,post=0" "lo=1,hi=3,pre=0.3,post=0.1"; do
    "${RUN[@]}" --method splitscheduled --set lam_down=3.0 --schedule window "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method splitscheduled --set lam_down=6.0 --schedule window "lo=1,hi=6,pre=0.3,post=0" --queue "$QUEUE"
"${RUN[@]}" --method splitscheduled --set lam_down=6.0 --schedule window "lo=1,hi=3,pre=0.3,post=0" --queue "$QUEUE"
"${RUN[@]}" --method splitscheduled --set lam_down=3.0 --schedule random "lo=1,hi=3,pre=0.3,post=0" --queue "$QUEUE"
# promotion scale falling with the step evidence
for hi in $Q75 $Q90 $Q95; do "${RUN[@]}" --method splitlocal --set lam_down=3.0 lo=0.0 hi=$hi lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"; done
"${RUN[@]}" --method splitlocal --set lam_down=3.0 lo=0.0 hi=$Q90 lam_lo=3.0 lam_hi=0.5 --queue "$QUEUE"
"${RUN[@]}" --method splitlocal --set lam_down=6.0 lo=0.0 hi=$Q90 lam_lo=6.0 lam_hi=1.0 --queue "$QUEUE"
"${RUN[@]}" --method splitlocal --set lam_down=6.0 lo=0.0 hi=$Q90 lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"
# per candidate: finer grid of the clip, joint and on the melody term
"${RUN[@]}" --method clipped --grid cfg_coef=4.0,6.0,8.0 clip=0.05,0.15 --queue "$QUEUE"
"${RUN[@]}" --method clipped --grid cfg_coef=4.0,8.0 clip=0.1 --queue "$QUEUE"
"${RUN[@]}" --method dualclipped --set lam_text=3.0 --grid lam_melody=4.0,8.0 clip=0.1,0.25 --queue "$QUEUE"
"${RUN[@]}" --method dualclipped --set lam_text=6.0 --grid lam_melody=6.0,8.0 clip=0.25 --queue "$QUEUE"
"${RUN[@]}" --method split --set lam_down=6.0 --grid lam_up=0.75,0.25 --queue "$QUEUE"
"${RUN[@]}" --method split --set lam_up=0.5 --grid lam_down=4.0,8.0,10.0 --queue "$QUEUE"
# the scale falls with the uncertainty of the conditional model (more guidance where it is confident)
"${RUN[@]}" --method local --set signal=entropy lo=$J25 hi=$J75 lam_lo=6.0 lam_hi=1.0 --queue "$QUEUE"
"${RUN[@]}" --method local --set signal=entropy lo=$J25 hi=$J75 lam_lo=4.0 lam_hi=2.0 --queue "$QUEUE"
"${RUN[@]}" --method local --set signal=entropy lo=$J25 hi=$J75 lam_lo=3.0 lam_hi=1.5 --queue "$QUEUE"
"${RUN[@]}" --method local --set signal=entropy lo=$J10 hi=$J50 lam_lo=4.5 lam_hi=1.5 --queue "$QUEUE"
"${RUN[@]}" --method local --set signal=entropy lo=$J50 hi=$J90 lam_lo=4.5 lam_hi=1.5 --queue "$QUEUE"
"${RUN[@]}" --method duallocal --set term=melody lam_text=3.0 signal=entropy lo=$E25 hi=$E75 lam_lo=4.5 lam_hi=1.5 --queue "$QUEUE"
"${RUN[@]}" --method duallocal --set term=melody lam_text=3.0 signal=entropy lo=$E25 hi=$E75 lam_lo=6.0 lam_hi=1.5 --queue "$QUEUE"
# windows on the melody scale: finer, and with the changes read from the conditioning chromagram
for w in "lo=1,hi=2,pre=0.2,post=0" "lo=1,hi=2.5,pre=0.3,post=0" "lo=1,hi=3,pre=0.25,post=0"; do
    "${RUN[@]}" --method dualscheduled --set lam_text=3.0 --schedule window "$w" --queue "$QUEUE"
done
for w in "lo=1,hi=3,pre=0.3,post=0" "lo=1,hi=2,pre=0.3,post=0" "lo=1,hi=3,pre=0.2,post=0"; do
    "${RUN[@]}" --method dualscheduled --set lam_text=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method scheduled --schedule cwindow "lo=1,hi=3,pre=0.2,post=0" --queue "$QUEUE"

# ---------------------------------------------------------------- round E: sensitivity of the promotion hold
Q50=0.025/0.019/0.014/0.013; Q75=0.07/0.042/0.026/0.021; Q90=0.19/0.1/0.05/0.036
M75=0.074/0.043/0.025/0.019; M90=0.22/0.12/0.055/0.035
# promotion held back before a change of the melody: sensitivity (joint scale)
for w in "lo=0,hi=3,pre=0.2,post=0" "lo=0,hi=3,pre=0.25,post=0" "lo=0,hi=3,pre=0.4,post=0" "lo=0.5,hi=3,pre=0.2,post=0" "lo=0.5,hi=3,pre=0.4,post=0" \
         "lo=0,hi=3,pre=0.3,post=0.1" "lo=0,hi=3,pre=0.3,post=0,cb=0" "lo=0,hi=3,pre=0.3,post=0,cb=123"; do
    "${RUN[@]}" --method splitscheduled --set lam_down=3.0 --schedule window "$w" --queue "$QUEUE"
done
for w in "lo=0,hi=3,pre=0.3,post=0" "lo=0.5,hi=3,pre=0.3,post=0" "lo=0,hi=3,pre=0.2,post=0"; do
    "${RUN[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method splitscheduled --set lam_down=6.0 --schedule window "lo=0,hi=6,pre=0.3,post=0" --queue "$QUEUE"
"${RUN[@]}" --method splitscheduled --set lam_down=6.0 --schedule window "lo=0,hi=3,pre=0.3,post=0" --queue "$QUEUE"
"${RUN[@]}" --method splitscheduled --set lam_down=3.0 --schedule random "lo=0,hi=3,pre=0.3,post=0" --queue "$QUEUE"
# promotion scale by step evidence: thresholds, floor of the scale, suppression scale
for hi in $Q50 $Q75; do "${RUN[@]}" --method splitlocal --set lam_down=3.0 lo=0.0 hi=$hi lam_lo=3.0 lam_hi=0.5 --queue "$QUEUE"; done
for hi in $Q50 $Q75 $Q90; do "${RUN[@]}" --method splitlocal --set lam_down=3.0 lo=0.0 hi=$hi lam_lo=3.0 lam_hi=0.0 --queue "$QUEUE"; done
"${RUN[@]}" --method splitlocal --set lam_down=3.0 lo=0.0 hi=$Q50 lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"
"${RUN[@]}" --method splitlocal --set lam_down=6.0 lo=0.0 hi=$Q75 lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"
"${RUN[@]}" --method splitlocal --set lam_down=6.0 lo=0.0 hi=$Q75 lam_lo=3.0 lam_hi=0.5 --queue "$QUEUE"
"${RUN[@]}" --method splitlocal --set lam_down=3.0 lo=0.0 hi=$Q75 lam_lo=1.0 lam_hi=3.0 --queue "$QUEUE"   # the other direction: promote more at high evidence
# the same on separate scales (text scale 3): the melody's promotion is held / follows its evidence
for w in "lo=0,hi=3,pre=0.3,post=0" "lo=0.5,hi=3,pre=0.3,post=0" "lo=0,hi=3,pre=0.2,post=0" "lo=1,hi=3,pre=0.3,post=0"; do
    "${RUN[@]}" --method dualhold --set lam_text=3.0 lam_melody=3.0 --schedule window "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method dualhold --set lam_text=3.0 lam_melody=3.0 --schedule cwindow "lo=0,hi=3,pre=0.3,post=0" --queue "$QUEUE"
"${RUN[@]}" --method dualhold --set lam_text=6.0 lam_melody=3.0 --schedule window "lo=0,hi=3,pre=0.3,post=0" --queue "$QUEUE"
"${RUN[@]}" --method dualhold --set lam_text=3.0 lam_melody=6.0 --schedule window "lo=0,hi=6,pre=0.3,post=0" --queue "$QUEUE"
DS=("${RUN[@]}" --method dualsplitlocal --set lam_text=3.0)
"${DS[@]}" lam_melody=3.0 lo=0.0 hi=$M75 lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"
"${DS[@]}" lam_melody=3.0 lo=0.0 hi=$M75 lam_lo=3.0 lam_hi=0.0 --queue "$QUEUE"
"${DS[@]}" lam_melody=3.0 lo=0.0 hi=$M90 lam_lo=3.0 lam_hi=0.0 --queue "$QUEUE"
"${DS[@]}" lam_melody=6.0 lo=0.0 hi=$M75 lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"
"${DS[@]}" lam_melody=6.0 lo=0.0 hi=1.0 lam_lo=0.5 lam_hi=0.5 --queue "$QUEUE"       # constant: promotion 0.5, suppression 6
"${DS[@]}" lam_melody=6.0 lo=0.0 hi=1.0 lam_lo=0.75 lam_hi=0.75 --queue "$QUEUE"
# constant sign-dependent scales, joint: neighbours of (0.75, 6)
"${RUN[@]}" --method split --set lam_up=0.75 --grid lam_down=4.0,8.0 --queue "$QUEUE"
"${RUN[@]}" --method split --set lam_up=0.6 lam_down=6.0 --queue "$QUEUE"

# ---------------------------------------------------------------- the same on 50 real-audio melodies
RUN=("${PY[@]}" -W ignore -m eval.run_songdescriber --split explore)
"${RUN[@]}" --method static --grid cfg_coef=1.0,1.5,2.0,3.0,6.0 --queue "$QUEUE"
"${RUN[@]}" --method dual --grid lam_text=3.0,6.0 lam_melody=1.5,2.0,3.0 --queue "$QUEUE"
"${RUN[@]}" --method adaptive --set lambda_max=3.0 tau=0.07/0.042/0.026/0.021 --queue "$QUEUE"
"${RUN[@]}" --method capped --set lambda_max=3.0 --grid tau=0.07/0.042/0.026/0.021,0.19/0.1/0.05/0.036 --queue "$QUEUE"
"${RUN[@]}" --method clipped --grid cfg_coef=3.0,6.0 clip=0.0,0.1,0.25 --queue "$QUEUE"
for w in "lo=1,hi=3,pre=0.3,post=0" "lo=1,hi=3,pre=0.15,post=0"; do "${RUN[@]}" --method scheduled --schedule cwindow "$w" --queue "$QUEUE"; done
"${RUN[@]}" --method local --set signal=evidence lo=0.0 hi=1.0 lam_lo=3.0 lam_hi=3.0 --queue "$QUEUE"
for w in "lo=1,hi=3,pre=0.15,post=0" "lo=1,hi=3,pre=0.2,post=0" "lo=1,hi=2,pre=0.2,post=0" "lo=1,hi=2,pre=0.15,post=0"; do
    "${RUN[@]}" --method dualscheduled --set lam_text=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method scheduled --schedule cwindow "lo=1,hi=3,pre=0.2,post=0" --queue "$QUEUE"
"${RUN[@]}" --method scheduled --schedule random "lo=1,hi=3,pre=0.15,post=0" --queue "$QUEUE"
"${RUN[@]}" --method dualclipped --set lam_text=3.0 --grid lam_melody=3.0,6.0 clip=0.1,0.25 --queue "$QUEUE"
for w in "lo=1,hi=3,pre=0.15,post=0" "lo=1,hi=3,pre=0.3,post=0"; do
    "${RUN[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method split --set lam_down=6.0 lam_up=0.5 --queue "$QUEUE"
"${RUN[@]}" --method local --set signal=entropy lo=$J25 hi=$J75 lam_lo=4.5 lam_hi=1.5 --queue "$QUEUE"
"${RUN[@]}" --method static --grid cfg_coef=1/1.5/2/3 --queue "$QUEUE"
"${RUN[@]}" --method static --set cfg_coef=1.5 temp=0.8 --queue "$QUEUE"
"${RUN[@]}" --method static --set cfg_coef=3.0 temp=0.8 --queue "$QUEUE"
for w in "lo=0,hi=3,pre=0.15,post=0" "lo=0,hi=3,pre=0.2,post=0" "lo=0,hi=3,pre=0.25,post=0" "lo=0.5,hi=3,pre=0.2,post=0" "lo=0.5,hi=3,pre=0.3,post=0"; do
    "${RUN[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method splitscheduled --set lam_down=3.0 --schedule random "lo=0,hi=3,pre=0.2,post=0" --queue "$QUEUE"
for w in "lo=0,hi=3,pre=0.15,post=0" "lo=0,hi=3,pre=0.25,post=0" "lo=0.5,hi=3,pre=0.25,post=0"; do
    "${RUN[@]}" --method dualhold --set lam_text=3.0 lam_melody=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
"${RUN[@]}" --method splitlocal --set lam_down=3.0 lo=0.0 hi=$Q75 lam_lo=3.0 lam_hi=1.0 --queue "$QUEUE"
"${RUN[@]}" --method dualsplitlocal --set lam_text=3.0 lo=0.0 hi=$M75 lam_lo=3.0 lam_hi=1.0 --grid lam_melody=3.0,6.0 --queue "$QUEUE"

# ---------------------------------------------------------------- round F: the rule from its own files
# src/infer_hold_cfg.py and src/infer_dual_hold_cfg.py; share=0.0 switches the limit on the share of the note off
P=("${PY[@]}" -W ignore -m eval.run_pop909 --split explore)
S=("${PY[@]}" -W ignore -m eval.run_songdescriber --split explore)
# length of the hold, scale during the hold, base scale (no limit on the share)
"${P[@]}" --method hold --set share=0.0 cfg_coef=3.0 lam_hold=0.0 --grid hold=0.1,0.15,0.2,0.25,0.3 --queue "$QUEUE"
"${P[@]}" --method hold --set share=0.0 cfg_coef=3.0 hold=0.2 --grid lam_hold=1.0,0.5,0.25,-0.5,-1.0,-2.0,-3.0 --queue "$QUEUE"
"${P[@]}" --method hold --set share=0.0 hold=0.2 --grid cfg_coef=2.0,4.0,6.0 lam_hold=0.0,-1.0 --queue "$QUEUE"
"${P[@]}" --method hold --set share=0.0 cfg_coef=3.0 lam_hold=-1.0 --grid hold=0.15,0.25 --queue "$QUEUE"
"${P[@]}" --method hold --set share=0.0 cfg_coef=3.0 hold=0.15 lam_hold=-2.0 --queue "$QUEUE"
"${S[@]}" --method hold --set share=0.0 cfg_coef=3.0 hold=0.2 --grid lam_hold=0.0,-1.0,-2.0 --queue "$QUEUE"
"${S[@]}" --method hold --set share=0.0 cfg_coef=3.0 hold=0.15 --grid lam_hold=0.0,-1.0 --queue "$QUEUE"
# separate scales with the hold on the melody term (no limit on the share)
"${P[@]}" --method dual_hold --set share=0.0 hold=0.2 lam_text=3.0 --grid lam_melody=3.0,2.0 lam_hold=0.0,-1.0 --queue "$QUEUE"
"${P[@]}" --method dual_hold --set share=0.0 hold=0.2 lam_text=6.0 lam_melody=2.0 --grid lam_hold=0.0,-1.0 --queue "$QUEUE"
"${S[@]}" --method dual_hold --set share=0.0 hold=0.2 lam_text=3.0 lam_melody=3.0 --grid lam_hold=0.0,-1.0 --queue "$QUEUE"
for w in "lo=0,hi=2,pre=0.2,post=0 3.0 2.0" "lo=0,hi=3,pre=0.2,post=0 3.0 3.0" "lo=0,hi=2,pre=0.2,post=0 6.0 2.0" \
         "lo=0,hi=3,pre=0.2,post=0 6.0 3.0" "lo=0,hi=6,pre=0.2,post=0 6.0 6.0"; do
    set -- $w; "${P[@]}" --method dualhold --set lam_text=$2 lam_melody=$3 --schedule cwindow "$1" --queue "$QUEUE"
done
# the hold on top of "no promotion anywhere", and promotion only inside the windows (the complement)
for w in "lo=0,hi=1,pre=0.2,post=0" "lo=0,hi=2,pre=0.2,post=0" "lo=3,hi=1,pre=0.2,post=0"; do
    "${P[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
# promotion scale by step evidence with one threshold for all codebooks
"${P[@]}" --method splitlocal --set lam_down=3.0 lo=0.0 lam_lo=3.0 lam_hi=1.0 --grid hi=0.03,0.1,0.3 --queue "$QUEUE"
# a scale by absolute position in the clip
for w in "lo=1,hi=3,start=0,end=1" "lo=1,hi=3,start=0,end=2" "lo=3,hi=1,start=0,end=2" "lo=1,hi=3,start=5,end=10"; do
    "${P[@]}" --method scheduled --schedule span "$w" --queue "$QUEUE"
done
for driver in eval.run_pop909 eval.run_songdescriber; do
    R=("${PY[@]}" -W ignore -m "$driver" --split explore)
    # the hold limited to a share of the note that ends at the change: from the schedule, then from the method file
    for w in "lo=0,hi=3,pre=0.3,post=0,frac=0.5" "lo=0,hi=3,pre=0.3,post=0,frac=0.67" "lo=0,hi=3,pre=0.2,post=0,frac=0.5" \
             "lo=-1,hi=3,pre=0.3,post=0,frac=0.5" "lo=-1,hi=3,pre=0.2,post=0,frac=0.5"; do
        "${R[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "$w" --queue "$QUEUE"
    done
    "${R[@]}" --method hold --set cfg_coef=3.0 hold=0.2 lam_hold=0.0 --grid share=0.33,0.5,0.67 --queue "$QUEUE"
    "${R[@]}" --method hold --set cfg_coef=3.0 hold=0.2 lam_hold=-1.0 share=0.5 --queue "$QUEUE"
    "${R[@]}" --method hold --set cfg_coef=3.0 hold=0.3 share=0.5 --grid lam_hold=0.0,-1.0 --queue "$QUEUE"
    "${R[@]}" --method hold --set cfg_coef=3.0 hold=1.0 lam_hold=0.0 --grid share=0.33,0.5 --queue "$QUEUE"   # the share alone
    "${R[@]}" --method hold --set cfg_coef=2.0 hold=0.2 lam_hold=0.0 share=0.5 --queue "$QUEUE"
    "${R[@]}" --method dual_hold --set hold=0.2 lam_hold=0.0 share=0.5 lam_text=3.0 --grid lam_melody=2.0,3.0 --queue "$QUEUE"
    "${R[@]}" --method dual_hold --set hold=0.2 lam_hold=0.0 share=0.5 lam_text=6.0 lam_melody=2.0 --queue "$QUEUE"
    # the hold together with a bound on the promoted evidence of every candidate
    "${R[@]}" --method holdclipped --set hold=0.2 share=0.5 lam_hold=0.0 cfg_coef=6.0 --grid clip=0.1,0.25 --queue "$QUEUE"
    "${R[@]}" --method holdclipped --set hold=0.2 share=0.5 lam_hold=0.0 cfg_coef=3.0 --grid clip=0.25,1.0 --queue "$QUEUE"
    "${R[@]}" --method holdclipped --set hold=0.2 share=0.5 lam_hold=-1.0 cfg_coef=6.0 clip=0.1 --queue "$QUEUE"
    "${R[@]}" --method holdclipped --set hold=0.2 share=0.0 lam_hold=0.0 cfg_coef=6.0 clip=0.1 --queue "$QUEUE"
    "${R[@]}" --method holdclipped --set hold=0.2 share=0.5 lam_hold=0.0 cfg_coef=4.0 clip=0.1 --queue "$QUEUE"
    "${R[@]}" --method dualholdclipped --set hold=0.2 share=0.5 lam_hold=0.0 lam_text=3.0 lam_melody=6.0 --grid clip=0.1,0.25 --queue "$QUEUE"
done
# which part of the hold matters: windows that stop `until` seconds before the change
for w in "lo=0,hi=3,pre=0.2,post=0,until=0.1" "lo=0,hi=3,pre=0.3,post=0,until=0.1" "lo=0,hi=3,pre=0.2,post=0,until=0.05" \
         "lo=0,hi=3,pre=0.15,post=0,until=0.05"; do
    "${P[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
for w in "lo=0,hi=3,pre=0.2,post=0,until=0.1" "lo=0,hi=3,pre=0.2,post=0,until=0.05" "lo=0,hi=3,pre=0.1,post=0"; do
    "${S[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "$w" --queue "$QUEUE"
done
# the rule with a zero melody in the unconditional branch ("zero null"; its constant scales: 01_static_cfg.sh)
for driver in eval.run_pop909 eval.run_songdescriber; do
    "${PY[@]}" -W ignore -m "$driver" --split explore --method hold+zn --set cfg_coef=3.0 hold=0.2 share=0.5 lam_hold=0.0 --queue "$QUEUE"
done
# three more seeds of the rule and of the constant scales it is compared with
"${P[@]}" --method static --grid cfg_coef=1.0,1.5,3.0 --seeds 1,2,3 --queue "$QUEUE"
"${P[@]}" --method hold --set cfg_coef=3.0 hold=0.2 --grid share=0.0,0.5 lam_hold=0.0,-1.0 --seeds 1,2,3 --queue "$QUEUE"

"${PY[@]}" -W ignore -m eval.runner --launch "$QUEUE"
for benchmark in pop909_explore sdd_explore; do "${PY[@]}" -W ignore -m eval.metrics "$benchmark" --seeds 0 > /dev/null; done
"${PY[@]}" -W ignore -m eval.compare pop909_explore --filter splitscheduled/ scheduled/ capped/ adaptive/ clipped/
"${PY[@]}" -W ignore -m eval.compare sdd_explore --exclude +zn
