#!/usr/bin/env bash
# docs/exploration/00_evidence_diagnostics.md -- what does the evidence d_t look like in MusicGen-melody?
# Teacher-forced on real music: the three candidate unconditional branches, the size of the evidence per codebook,
# where a constant scale acts, tail noise. Then (after 01_static_cfg.sh) the evidence around note changes.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
RUNS="$PROJECT_ROOT/outputs/runs/pop909_explore"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$("${PY[@]}" -c 'from common import gpu; print(gpu.pick_gpus(1)[0])')}"

"${PY[@]}" -W ignore -m eval.evidence_analysis teacher --clips 256
if [ -f "$RUNS/static/cfg_coef=1/seed0/DONE" ]; then
    "${PY[@]}" -W ignore -m eval.evidence_analysis onsets "$RUNS/static/cfg_coef=1/seed0" "$RUNS/static/cfg_coef=3/seed0"
fi
