#!/usr/bin/env bash
# Checks: infer_base.py against upstream MusicGen (identical tokens), the guidance rules against their formulas,
# the condition mixins, and the trace bookkeeping of the evaluation.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$("${PY[@]}" -c 'from common import gpu; print(gpu.pick_gpus(1)[0])')}"

"${PY[@]}" -W ignore -m tests.test_parity
"${PY[@]}" -W ignore -m tests.test_guidance
