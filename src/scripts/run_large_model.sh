#!/usr/bin/env bash
# The larger model, facebook/musicgen-melody-large (3.3 B parameters), on the 50 development melodies of POP909:
# constant scales, the proposal's rule, the promotion hold and clipped CFG (docs/final_method.md, "The larger model");
# constant scales and the promotion hold on the 50 real-audio development melodies; no guidance, the default scale
# and the promotion hold on the two held-out sets.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
RUN=("${PY[@]}" -W ignore -m eval.run_pop909 --split explore --model facebook/musicgen-melody-large)
QUEUE="$(mktemp)"

"${RUN[@]}" --method static --grid cfg_coef=1.0,1.5,2.0,3.0 --queue "$QUEUE"
"${RUN[@]}" --method adaptive --set lambda_max=3.0 tau=0.07/0.042/0.026/0.021 --queue "$QUEUE"
"${RUN[@]}" --method hold --set hold=0.2 cfg_coef=3.0 --grid share=0.5,0.0 lam_hold=0.0,-1.0 --queue "$QUEUE"
"${RUN[@]}" --method clipped --set cfg_coef=6.0 clip=0.1 --queue "$QUEUE"
RUN=("${PY[@]}" -W ignore -m eval.run_songdescriber --split explore --model facebook/musicgen-melody-large)
"${RUN[@]}" --method static --grid cfg_coef=1.0,1.5,3.0 --queue "$QUEUE"
"${RUN[@]}" --method hold --set cfg_coef=3.0 hold=0.2 share=0.5 lam_hold=0.0 --queue "$QUEUE"
for driver in eval.run_pop909 eval.run_songdescriber; do
    RUN=("${PY[@]}" -W ignore -m "$driver" --split final --model facebook/musicgen-melody-large)
    "${RUN[@]}" --method static --grid cfg_coef=3.0,1.0 --queue "$QUEUE"
    "${RUN[@]}" --method hold --set cfg_coef=3.0 hold=0.2 share=0.5 lam_hold=0.0 --queue "$QUEUE"
done
"${PY[@]}" -W ignore -m eval.runner --launch "$QUEUE"
for benchmark in pop909_explore sdd_explore pop909_final sdd_final; do
    "${PY[@]}" -W ignore -m eval.metrics "$benchmark@musicgen-melody-large" --seeds 0
done
