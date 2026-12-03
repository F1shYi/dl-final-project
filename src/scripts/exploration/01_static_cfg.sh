#!/usr/bin/env bash
# docs/exploration/01_static_cfg.md -- what does a constant scale do to a time-aligned melody?
# Sweep of lambda for MusicGen's unconditional branch ("static") and for the zero null ("static+zn"), three more
# seeds at lambda = 3 (noise floor), and upstream's fp16 numerics ("vanilla") as a cross-check of the baseline.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
RUN=("${PY[@]}" -W ignore -m eval.run_pop909 --split explore)
GRID="cfg_coef=1,1.5,2,2.5,3,3.5,4,5,6,7,8,10"

"${RUN[@]}" --method static    --grid "$GRID"
"${RUN[@]}" --method static+zn --grid "$GRID"
"${RUN[@]}" --method static    --set cfg_coef=3.0 --seeds 1,2,3
"${RUN[@]}" --method vanilla   --set cfg_coef=3.0
"${PY[@]}" -W ignore -m eval.metrics pop909_explore --seeds 0
