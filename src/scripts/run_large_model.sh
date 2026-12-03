#!/usr/bin/env bash
# The same comparison with the larger model, facebook/musicgen-melody-large (3.3 B parameters), on the 50
# development melodies of POP909 (docs/final_method.md, "The larger model").
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
RUN=("${PY[@]}" -W ignore -m eval.run_pop909 --split explore --model facebook/musicgen-melody-large)
QUEUE="$(mktemp)"

"${RUN[@]}" --method static     --set cfg_coef=3.0 --queue "$QUEUE"                               # as released
"${RUN[@]}" --method static+zn  --grid cfg_coef=1.0,3.0 --queue "$QUEUE"
"${RUN[@]}" --method clipped+zn --set cfg_coef=3.0 --grid clip=0.25,0.0 --queue "$QUEUE"
"${RUN[@]}" --method static+zn  --set cfg_coef=3.0 --melody-delay 0.128 --queue "$QUEUE"
"${RUN[@]}" --method clipped+zn --set cfg_coef=3.0 clip=0.25 --melody-delay 0.128 --queue "$QUEUE"
"${PY[@]}" -W ignore -m eval.runner --launch "$QUEUE" 3
"${PY[@]}" -W ignore -m eval.metrics "pop909_explore@musicgen-melody-large" --seeds 0
"${PY[@]}" -W ignore -m eval.report "pop909_explore@musicgen-melody-large" \
    > "$PROJECT_ROOT/outputs/metrics/pop909_explore@musicgen-melody-large_report.md"
