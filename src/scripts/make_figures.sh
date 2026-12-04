#!/usr/bin/env bash
# Rebuild the metrics, the figures of the write-up (docs/figures/*.png) and its tables (outputs/metrics/report.md)
# from the finished runs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
RUNS="$PROJECT_ROOT/outputs/runs"

LARGE="@musicgen-melody-large"
for benchmark in pop909_explore sdd_explore pop909_final sdd_final \
                 "pop909_explore$LARGE" "sdd_explore$LARGE" "pop909_final$LARGE" "sdd_final$LARGE"; do
    if [ -d "$RUNS/$benchmark" ]; then "${PY[@]}" -W ignore -m eval.metrics "$benchmark" --seeds 0 > /dev/null; fi
done
for benchmark in pop909_final sdd_final; do  # the runs that have a second seed, both seeds pooled
    if [ -d "$RUNS/$benchmark/static/cfg_coef=3/seed1" ]; then
        "${PY[@]}" -W ignore -m eval.metrics "$benchmark" --seeds 0,1 --name "${benchmark}_2seeds" > /dev/null
    fi
done
"${PY[@]}" -W ignore -m eval.plot_figures
"${PY[@]}" -W ignore -m eval.report > "$PROJECT_ROOT/outputs/metrics/report.md"
echo "wrote outputs/metrics/report.md"
