#!/usr/bin/env bash
# docs/exploration/03_dual_cfg.md -- is it the text or the melody guidance that makes the melody early?
# Separate scales for the text evidence and the melody evidence (three CFG branches).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

"${PY[@]}" -W ignore -m eval.run_pop909 --split explore --method dual+zn \
    --grid lam_text=1,1.5,2,3,4,6 lam_melody=1,1.5,2,3,4,6,8
"${PY[@]}" -W ignore -m eval.metrics pop909_explore --seeds 0
