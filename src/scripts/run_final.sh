#!/usr/bin/env bash
# Full-scale comparison on the held-out sets (one seed), with the configurations frozen in
# docs/exploration/06_freeze.md: 859 POP909 melodies and 656 real-audio melodies from Song Describer.
#   usage: run_final.sh [pop909|sdd|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
WHAT="${1:-all}"
QUEUE="$(mktemp)"

if [ "$WHAT" = pop909 ] || [ "$WHAT" = all ]; then
    RUN=("${PY[@]}" -W ignore -m eval.run_pop909 --split final --queue "$QUEUE")
    "${RUN[@]}" --method static      --grid cfg_coef=1.0,1.5,2.0,3.0,6.0                       # MusicGen as released
    "${RUN[@]}" --method static+zn   --grid cfg_coef=1.5,2.0,3.0,6.0                           # zero null
    "${RUN[@]}" --method adaptive    --set lambda_max=3.0 tau=0.07/0.042/0.026/0.021           # the proposal
    "${RUN[@]}" --method adaptive+zn --set lambda_max=3.0 tau=0.044/0.03/0.02/0.016
    "${RUN[@]}" --method clipped+zn  --set cfg_coef=3.0 --grid clip=0.25,0.0                   # clipped CFG
    "${RUN[@]}" --method clipped+zn  --set cfg_coef=6.0 clip=0.0
    "${RUN[@]}" --method static+zn   --grid cfg_coef=1.5,3.0 --melody-delay 0.128              # melody delay
    "${RUN[@]}" --method clipped+zn  --set cfg_coef=3.0 clip=0.25 --melody-delay 0.128         # both
    "${RUN[@]}" --method clipped+zn  --set cfg_coef=3.0 clip=0.0  --melody-delay 0.064
    "${RUN[@]}" --method capped+zn   --set lambda_max=3.0 tau=0.1/0.062/0.036/0.027            # the proposal's rule, reversed (addendum)
fi
if [ "$WHAT" = sdd ] || [ "$WHAT" = all ]; then
    RUN=("${PY[@]}" -W ignore -m eval.run_songdescriber --split final --queue "$QUEUE")
    "${RUN[@]}" --method static      --set cfg_coef=3.0
    "${RUN[@]}" --method static+zn   --grid cfg_coef=1.0,1.5,3.0
    "${RUN[@]}" --method adaptive+zn --set lambda_max=3.0 tau=0.044/0.03/0.02/0.016
    "${RUN[@]}" --method clipped+zn  --set cfg_coef=3.0 --grid clip=0.25,0.0
    "${RUN[@]}" --method static+zn   --set cfg_coef=3.0 --melody-delay 0.128
    "${RUN[@]}" --method clipped+zn  --set cfg_coef=3.0 clip=0.25 --melody-delay 0.128
    "${RUN[@]}" --method capped+zn   --set lambda_max=3.0 tau=0.1/0.062/0.036/0.027
fi
"${PY[@]}" -W ignore -m eval.runner --launch "$QUEUE"

if [ "$WHAT" = pop909 ] || [ "$WHAT" = all ]; then "${PY[@]}" -W ignore -m eval.metrics pop909_final --seeds 0; fi
if [ "$WHAT" = sdd ] || [ "$WHAT" = all ]; then "${PY[@]}" -W ignore -m eval.metrics sdd_final --seeds 0; fi
