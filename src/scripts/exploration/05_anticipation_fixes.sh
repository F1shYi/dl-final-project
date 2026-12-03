#!/usr/bin/env bash
# docs/exploration/05_anticipation_fixes.md -- holding guidance back where the evidence is high.
#   A  clipped CFG: sweep of the clip and of lambda
#   B  the proposal's rule reversed (evidence-capped), tau at the 75th / 90th / 95th / 99th percentile of s_t
#   C  no guidance in a window before every known note change (melody-aware schedule)
#   D  melody delay, for static CFG and for clipped CFG
#   E  clip + delay; the delay as a mixin (+delay) instead of the runner's --melody-delay
#   F  the same on 50 real-audio melodies
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
RUN=("${PY[@]}" -W ignore -m eval.run_pop909 --split explore)
QUEUE="$(mktemp)"

"${RUN[@]}" --method clipped+zn --grid cfg_coef=3.0 clip=0.25,0.5,1.0,2.0 --queue "$QUEUE"                   # A
"${RUN[@]}" --method clipped+zn --grid cfg_coef=6.0 clip=0.5,1.0 --queue "$QUEUE"
"${RUN[@]}" --method clipped+zn --grid cfg_coef=3.0,6.0,10.0 clip=0.0,0.05,0.1 --queue "$QUEUE"
"${RUN[@]}" --method clipped+zn --grid cfg_coef=6.0,10.0 clip=0.25 --queue "$QUEUE"
"${RUN[@]}" --method clipped+zn --grid cfg_coef=1.5 clip=0.0,0.25 --queue "$QUEUE"
"${RUN[@]}" --method clipped+zn --set cfg_coef=2.0 clip=0.0 --queue "$QUEUE"
"${RUN[@]}" --method clipped    --set cfg_coef=3.0 clip=0.0 --queue "$QUEUE"                                 # MusicGen's branch
"${RUN[@]}" --method capped+zn  --grid lambda_max=3.0,6.0 \
    tau=0.044/0.03/0.02/0.016,0.1/0.062/0.036/0.027,0.17/0.1/0.053/0.038,0.45/0.24/0.11/0.075 --queue "$QUEUE"  # B
for window in "lo=1,hi=3,pre=0.3,post=0" "lo=1,hi=3,pre=0.15,post=0" "lo=1,hi=6,pre=0.3,post=0"; do          # C
    "${RUN[@]}" --method scheduled+zn --schedule window "$window" --queue "$QUEUE"
done
for delay in 0.064 0.128; do                                                                                 # D
    "${RUN[@]}" --method static+zn  --grid cfg_coef=1.0,1.5,2.0,3.0 --melody-delay "$delay" --queue "$QUEUE"
    "${RUN[@]}" --method clipped+zn --set cfg_coef=3.0 clip=0.25    --melody-delay "$delay" --queue "$QUEUE"
done
"${RUN[@]}" --method static+zn --grid cfg_coef=3.0,6.0 --melody-delay 0.192 --queue "$QUEUE"
"${RUN[@]}" --method static    --set cfg_coef=3.0      --melody-delay 0.128 --queue "$QUEUE"
for delay in 0.032 0.064; do                                                                                 # E
    "${RUN[@]}" --method clipped+zn --grid cfg_coef=3.0,6.0 --set clip=0.0 --melody-delay "$delay" --queue "$QUEUE"
done
"${RUN[@]}" --method clipped+zn+delay --set cfg_coef=3.0 clip=0.25 --queue "$QUEUE"

RUN=("${PY[@]}" -W ignore -m eval.run_songdescriber --split explore)                                         # F
"${RUN[@]}" --method static     --set cfg_coef=3.0 --queue "$QUEUE"
"${RUN[@]}" --method static+zn  --grid cfg_coef=1.0,1.5,3.0 --queue "$QUEUE"
"${RUN[@]}" --method static+zn  --set cfg_coef=3.0 --melody-delay 0.128 --queue "$QUEUE"
"${RUN[@]}" --method clipped+zn --grid cfg_coef=3.0,6.0 --set clip=0.0 --queue "$QUEUE"

"${PY[@]}" -W ignore -m eval.runner --launch "$QUEUE"
"${PY[@]}" -W ignore -m eval.metrics pop909_explore --seeds 0
"${PY[@]}" -W ignore -m eval.metrics sdd_explore --seeds 0
