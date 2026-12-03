#!/usr/bin/env bash
# docs/exploration/04_adaptive_cfg.md -- the proposal: lambda_t = 1 + (lambda_max - 1) min(1, s_t / tau).
# tau is fixed in nats at the 75th and 95th percentile of s_t under static lambda = 3, one value per codebook,
# plus one run with a single tau for all codebooks. Controls: the same lambda_t values shuffled over time, and
# one constant per codebook (run after the adaptive runs they derive from).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
RUN=("${PY[@]}" -W ignore -m eval.run_pop909 --split explore)
PROPOSAL="adaptive+zn/lambda_max=3,tau=0.044_0.03_0.02_0.016"

"${RUN[@]}" --method adaptive    --grid lambda_max=3.0,6.0 tau=0.07/0.042/0.026/0.021,0.32/0.17/0.078/0.051   # MusicGen's branch
"${RUN[@]}" --method adaptive    --set lambda_max=3.0 tau=0.084
"${RUN[@]}" --method adaptive+zn --grid lambda_max=3.0,6.0 tau=0.044/0.03/0.02/0.016,0.17/0.1/0.053/0.038     # zero null
"${RUN[@]}" --method scheduled+zn --schedule shuffle  "$PROPOSAL"
"${RUN[@]}" --method scheduled+zn --schedule codebook "$PROPOSAL"
"${PY[@]}" -W ignore -m eval.metrics pop909_explore --seeds 0
