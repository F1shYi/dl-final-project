#!/usr/bin/env bash
# docs/exploration/02_knockouts.md -- on which tokens does guidance matter?
# Guide only the high-evidence or only the low-evidence tokens (split at per-codebook quantiles of
# s_t = KL(p_c || p_u) measured under static lambda = 3), or only some codebooks; the rest gets lambda = 1.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
RUN=("${PY[@]}" -W ignore -m eval.run_pop909 --split explore)

# evidence thresholds in nats, one per codebook: the 50th / 75th / 90th percentile of s_t
API_Q="threshold=0.025/0.019/0.014/0.012,0.07/0.042/0.026/0.021,0.19/0.1/0.05/0.036"      # MusicGen's unconditional branch
ZN_Q="threshold=0.018/0.014/0.011/0.0093,0.044/0.03/0.02/0.016,0.1/0.062/0.036/0.027"     # zero null

"${RUN[@]}" --method gated    --grid cfg_coef=3.0,6.0 keep=high,low "$API_Q"
"${RUN[@]}" --method gated+zn --grid cfg_coef=3.0,6.0 keep=high,low "$ZN_Q"
"${RUN[@]}" --method gated    --grid cfg_coef=3.0,6.0 codebooks=0,123     # one group of codebooks guided on every token
"${RUN[@]}" --method gated+zn --grid cfg_coef=3.0,6.0 codebooks=0,123
"${PY[@]}" -W ignore -m eval.metrics pop909_explore --seeds 0
